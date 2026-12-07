/*---------------------------------------------------------------------------*\
  calcCastingFields — Custom OpenFOAM v2606 C++ Post-Processing Utility
  Reads transient region 'metal' temperature history T(x,t), computes:
    - Local solidification time t_SL [s] (T_liq=616.0C -> T_sol=550.7C)
    - Exact 3D |grad(T)| and |dT/dt| at T_Ny = T_sol + 0.1*DeltaT_f = 557.23C
    - Carlson & Beckermann (2009) Dimensionless Niyama Ny* & Shrinkage Porosity g_p [%]
    - Santamaria et al. (2022) SDAS [um] & T6 Mechanical Strength UTS [MPa]
  Writes both native 3D OpenFOAM volScalarFields (for ParaView) and a clean
  2D symmetry-plane CSV (midplane_fields.csv) for PyTorch full-field surrogates.
\*---------------------------------------------------------------------------*/

#include "fvCFD.H"
#include "OFstream.H"
#include <cmath>

int main(int argc, char *argv[])
{
    argList::addOption("region", "name", "Metal region name (default: metal)");
    argList::addOption("yMax", "scalar", "Symmetry midplane y-cutoff [m] (default: 0.0045)");

    #include "setRootCase.H"
    #include "createTime.H"

    const word regionName = args.getOrDefault<word>("region", "metal");
    const scalar yMax = args.getOrDefault<scalar>("yMax", 0.0045);

    instantList timeDirs = timeSelector::select0(runTime, args);
    if (timeDirs.size() < 2)
    {
        FatalErrorInFunction
            << "Need at least 2 time directories to compute cooling rates."
            << exit(FatalError);
    }

    runTime.setTime(timeDirs[0], 0);
    fvMesh mesh
    (
        IOobject
        (
            regionName,
            runTime.timeName(),
            runTime,
            IOobject::MUST_READ
        )
    );

    const label nCells = mesh.nCells();
    const vectorField& C = mesh.C();

    // Verified A356 Constants — Carlson & Beckermann (2009) Table II + Santamaria (2022)
    const scalar Tliq = 889.15;    // 616.0 C
    const scalar Tsol = 823.85;    // 550.7 C
    const scalar dTf  = 65.3;      // K
    const scalar TNy  = Tsol + 0.1*dTf; // 830.38 K (557.23 C)

    // Carlson & Beckermann (2009) Eq. (12) prefactor:
    // Ny* = C_lambda * (G / Tdot^(5/6)) * sqrt(DeltaP_cr / (mu_l * beta * dTf))
    // Careful with SI units:
    //   C_lambda = 40.9e-6 [m * (K/s)^(1/3)]
    //   G        = [K/m]
    //   Tdot     = [K/s]
    //   DeltaP   = 1.01e5 [Pa], mu_l = 1.58e-3 [Pa*s], beta = 0.0589, dTf = 65.3 [K]
    //   Check units: [m * K^(1/3) * s^(-1/3)] * [K/m] / [K^(5/6) * s^(-5/6)] * [Pa / (Pa*s*K)]^(1/2)
    //              = [K^(1/2) * s^(1/2)] * [s^(-1/2) * K^(-1/2)] = dimensionless!
    const scalar C_lambda = 40.9e-6;
    const scalar mu_l     = 1.58e-3;
    const scalar beta     = 0.0589;
    const scalar betaP    = 5.57;   // max shrinkage pore volume % (beta' * 100)
    const scalar dP_cr    = 1.01e5;
    const scalar nyPref   = C_lambda * std::sqrt(dP_cr / (mu_l * beta * dTf));

    // Per-cell tracking arrays
    scalarField Tinit(nCells, 0.0);
    scalarField tLiq(nCells, -1.0);
    scalarField tSol(nCells, -1.0);
    scalarField G_Ny(nCells, -1.0);
    scalarField Tdot_Ny(nCells, -1.0);

    scalarField Tprev(nCells, 0.0);
    scalarField Gprev(nCells, 0.0);
    scalar tPrev = 0.0;

    forAll(timeDirs, ti)
    {
        runTime.setTime(timeDirs[ti], ti);
        const scalar tCur = runTime.value();

        volScalarField T
        (
            IOobject
            (
                "T",
                runTime.timeName(),
                mesh,
                IOobject::MUST_READ,
                IOobject::NO_WRITE
            ),
            mesh
        );

        volScalarField magG("magGradT", mag(fvc::grad(T)));

        if (ti == 0)
        {
            forAll(T, c)
            {
                Tinit[c] = T[c];
                Tprev[c] = T[c];
                Gprev[c] = magG[c];
                if (T[c] <= Tliq)
                {
                    tLiq[c] = tCur;
                }
                if (T[c] <= TNy)
                {
                    // Already below Niyama evaluation temp during filling (cold-shut zone):
                    // use initial gradient and fast filling cooling rate (~20 K/s) instead of fallback 1.0/0.05
                    G_Ny[c] = max(magG[c], 500.0);
                    Tdot_Ny[c] = 20.0;
                }
                if (T[c] <= Tsol)
                {
                    tSol[c] = tCur + 0.5;
                }
            }
            tPrev = tCur;
            continue;
        }

        const scalar dt = max(tCur - tPrev, SMALL);

        forAll(T, c)
        {
            const scalar T0 = Tprev[c];
            const scalar T1 = T[c];

            if (tLiq[c] < 0.0 && T0 >= Tliq && T1 <= Tliq)
            {
                const scalar frac = (T0 - Tliq) / max(T0 - T1, SMALL);
                tLiq[c] = tPrev + frac * dt;
            }

            if (Tdot_Ny[c] < 0.0 && T0 >= TNy && T1 <= TNy)
            {
                const scalar frac = (T0 - TNy) / max(T0 - T1, SMALL);
                G_Ny[c] = Gprev[c] + frac * (magG[c] - Gprev[c]);
                Tdot_Ny[c] = max((T0 - T1) / dt, 1e-4);
            }

            if (tSol[c] < 0.0 && T0 >= Tsol && T1 <= Tsol)
            {
                const scalar frac = (T0 - Tsol) / max(T0 - T1, SMALL);
                tSol[c] = tPrev + frac * dt;
            }

            Tprev[c] = T1;
            Gprev[c] = magG[c];
        }
        tPrev = tCur;
    }

    // Create native 3D OpenFOAM output fields at latest time for ParaView
    runTime.setTime(timeDirs.last(), timeDirs.size() - 1);

    volScalarField f_tSL
    (
        IOobject("tSL", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
        mesh, dimensionedScalar("tSL", dimTime, 0.0)
    );
    volScalarField f_NyStar
    (
        IOobject("NyStar", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
        mesh, dimensionedScalar("NyStar", dimless, 0.0)
    );
    volScalarField f_gp
    (
        IOobject("porosityPct", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
        mesh, dimensionedScalar("porosityPct", dimless, 0.0)
    );
    volScalarField f_SDAS
    (
        IOobject("SDAS", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
        mesh, dimensionedScalar("SDAS", dimless, 0.0)
    );
    volScalarField f_UTS
    (
        IOobject("UTS", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
        mesh, dimensionedScalar("UTS", dimless, 0.0)
    );

    scalar maxPorosity = 0.0;
    scalar minNyStar = 1e9;
    scalar minUTS = 1e9;
    scalar maxSDAS = 0.0;
    scalar maxTSL = 0.0;
    scalar volPorous01 = 0.0;
    scalar volTotal = 0.0;
    const scalarField& V = mesh.V();

    OFstream csvFile(runTime.path()/"midplane_fields.csv");
    csvFile << "x_mm,z_mm,T_init_C,t_SL_s,G_K_m,Tdot_K_s,Ny_star,porosity_pct,SDAS_um,UTS_MPa\n";

    for (label c = 0; c < nCells; ++c)
    {
        const scalar tsl = (tLiq[c] >= 0.0 && tSol[c] > tLiq[c]) ? (tSol[c] - tLiq[c]) : max(tPrev - max(tLiq[c], 0.0), 0.1);
        const scalar Gc  = max(G_Ny[c], 1.0);
        const scalar Td  = max(Tdot_Ny[c], 0.05);

        const scalar nyStar = max(nyPref * Gc / std::pow(Td, 5.0/6.0), 1e-4);

        // Carlson & Beckermann (2009) Table III piecewise fit for A356 shrinkage porosity %
        scalar gp = 0.0;
        if (nyStar <= 1.43)
        {
            gp = std::min(betaP, -2.068*std::log10(nyStar) + 3.160);
        }
        else if (nyStar <= 18.0)
        {
            gp = 4.024 * std::pow(nyStar, -0.9786);
        }
        else
        {
            gp = 7.771 * std::pow(nyStar, -1.206);
        }
        gp = std::max(scalar(0.0), std::min(betaP, gp));

        // Santamaria et al. (2022) Eq. (2) & Eq. (10) (T6 165C/280min)
        const scalar sdas = 10.314 * std::pow(tsl, 0.326);
        const scalar uts  = 354.071 - 1.534 * sdas;

        f_tSL[c]    = tsl;
        f_NyStar[c] = nyStar;
        f_gp[c]     = gp;
        f_SDAS[c]   = sdas;
        f_UTS[c]    = uts;

        volTotal += V[c];
        if (gp >= 0.1) volPorous01 += V[c];
        if (gp > maxPorosity) maxPorosity = gp;
        if (nyStar < minNyStar) minNyStar = nyStar;
        if (uts < minUTS) minUTS = uts;
        if (sdas > maxSDAS) maxSDAS = sdas;
        if (tsl > maxTSL) maxTSL = tsl;

        if (C[c].y() <= yMax)
        {
            csvFile
                << C[c].x()*1e3 << "," << C[c].z()*1e3 << ","
                << (Tinit[c] - 273.15) << "," << tsl << ","
                << Gc << "," << Td << ","
                << nyStar << "," << gp << ","
                << sdas << "," << uts << "\n";
        }
    }

    f_tSL.write();
    f_NyStar.write();
    f_gp.write();
    f_SDAS.write();
    f_UTS.write();

    const scalar porousVolPct = 100.0 * volPorous01 / max(volTotal, SMALL);

    Info<< "CAST_SUMMARY"
        << " max_tSL_s=" << maxTSL
        << " min_NyStar=" << minNyStar
        << " max_porosity_pct=" << maxPorosity
        << " porous_vol_gt0p1_pct=" << porousVolPct
        << " max_SDAS_um=" << maxSDAS
        << " min_UTS_MPa=" << minUTS
        << endl;

    return 0;
}

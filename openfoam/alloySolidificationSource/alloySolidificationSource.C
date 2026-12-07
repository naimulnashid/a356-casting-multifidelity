/*---------------------------------------------------------------------------*\
  Custom A356 Non-Isothermal Alloy Solidification fvOption
  Two-stage liquid fraction curve (primary alpha-Al + Al-Si eutectic arrest),
  Voller-Swaminathan enthalpy-consistent update, Carman-Kozeny Darcy drag,
  and Boussinesq buoyancy for OpenFOAM v2606 chtMultiRegionFoam.
\*---------------------------------------------------------------------------*/

#include "alloySolidificationSource.H"
#include "fvMatrices.H"
#include "basicThermo.H"
#include "gravityMeshObject.H"
#include "zeroGradientFvPatchFields.H"
#include "extrapolatedCalculatedFvPatchFields.H"
#include "addToRunTimeSelectionTable.H"
#include "geometricOneField.H"

namespace Foam
{
namespace fv
{
    defineTypeNameAndDebug(alloySolidificationSource, 0);
    addToRunTimeSelectionTable(option, alloySolidificationSource, dictionary);
}
}

const Foam::Enum<Foam::fv::alloySolidificationSource::thermoMode>
Foam::fv::alloySolidificationSource::thermoModeTypeNames_
({
    { thermoMode::mdThermo, "thermo" },
    { thermoMode::mdLookup, "lookup" },
});


Foam::tmp<Foam::volScalarField>
Foam::fv::alloySolidificationSource::Cp() const
{
    switch (mode_)
    {
        case mdThermo:
        {
            const auto& thermo =
                mesh_.lookupObject<basicThermo>(basicThermo::dictName);
            return thermo.Cp();
        }
        case mdLookup:
        {
            if (CpName_ == "CpRef")
            {
                const scalar CpRef = coeffs_.get<scalar>("CpRef");
                return volScalarField::New
                (
                    IOobject::scopedName(name_, "Cp"),
                    mesh_,
                    dimensionedScalar
                    (
                        "Cp",
                        dimEnergy/dimMass/dimTemperature,
                        CpRef
                    ),
                    fvPatchFieldBase::extrapolatedCalculatedType()
                );
            }
            return mesh_.lookupObject<volScalarField>(CpName_);
        }
        default:
        {
            FatalErrorInFunction
                << "Unhandled thermo mode: " << thermoModeTypeNames_[mode_]
                << abort(FatalError);
        }
    }
    return nullptr;
}


Foam::scalar Foam::fv::alloySolidificationSource::fLiqTarget
(
    const scalar T
) const
{
    if (T >= Tliq_)
    {
        return 1.0;
    }
    if (T <= Tsol_)
    {
        return 0.0;
    }
    if (T >= Teut_)
    {
        return fEut_ + (1.0 - fEut_)*(T - Teut_)/max(Tliq_ - Teut_, SMALL);
    }
    return fEut_*(T - Tsol_)/max(Teut_ - Tsol_, SMALL);
}


void Foam::fv::alloySolidificationSource::invCurve
(
    const scalar fl,
    scalar& Tstar,
    scalar& dfdT
) const
{
    if (fl >= fEut_)
    {
        const scalar dT1 = max(Tliq_ - Teut_, SMALL);
        Tstar = Teut_ + (fl - fEut_)/max(1.0 - fEut_, SMALL)*dT1;
        dfdT = (1.0 - fEut_)/dT1;
    }
    else
    {
        const scalar dT2 = max(Teut_ - Tsol_, SMALL);
        Tstar = Tsol_ + fl/max(fEut_, SMALL)*dT2;
        dfdT = fEut_/dT2;
    }
}


void Foam::fv::alloySolidificationSource::update(const volScalarField& Cp)
{
    const label ti = mesh_.time().timeIndex();
    const bool newStep = (curTimeIndex_ != ti);

    if (mesh_.topoChanging())
    {
        deltaT_.resize(cells_.size());
    }

    if (newStep)
    {
        // Trigger oldTime snapshot once at start of each new time step
        alpha1_.oldTime();
        curTimeIndex_ = ti;
    }

    const auto& T = mesh_.lookupObject<volScalarField>(TName_);

    forAll(cells_, i)
    {
        const label celli = cells_[i];
        const scalar Tc = T[celli];
        const scalar Cpc = Cp[celli];
        const scalar flCur = alpha1_[celli];

        // Exact equilibrium limits outside the freezing range
        scalar alpha1New = flCur;
        if (Tc >= Tliq_ && flCur >= 1.0 - 1e-9)
        {
            alpha1New = 1.0;
        }
        else if (Tc <= Tsol_ && flCur <= 1e-9)
        {
            alpha1New = 0.0;
        }
        else
        {
            scalar Tstar = Teut_;
            scalar dfdT = 1.0/max(Tliq_ - Tsol_, SMALL);
            invCurve(flCur, Tstar, dfdT);

            // Voller-Swaminathan enthalpy-consistent update:
            // Ensures d(Cp*T + L*fl) matches heat extracted without oscillation
            const scalar denom = L_ + Cpc/max(dfdT, SMALL);
            alpha1New = flCur + relax_*Cpc*(Tc - Tstar)/denom;
        }

        alpha1_[celli] = clamp(alpha1New, zero_one{});
        deltaT_[i] = Tc - Tliq_;
    }

    alpha1_.correctBoundaryConditions();
}


Foam::fv::alloySolidificationSource::alloySolidificationSource
(
    const word& sourceName,
    const word& modelType,
    const dictionary& dict,
    const fvMesh& mesh
)
:
    fv::cellSetOption(sourceName, modelType, dict, mesh),
    Tliq_(coeffs_.get<scalar>("Tliq")),
    Teut_(coeffs_.get<scalar>("Teut")),
    Tsol_(coeffs_.get<scalar>("Tsol")),
    fEut_(coeffs_.getOrDefault<scalar>("fEut", 0.48)),
    L_(coeffs_.get<scalar>("L")),
    relax_(coeffs_.getOrDefault<scalar>("relax", 0.7)),
    mode_(thermoModeTypeNames_.get("thermoMode", coeffs_)),
    rhoRef_(coeffs_.get<scalar>("rhoRef")),
    TName_(coeffs_.getOrDefault<word>("T", "T")),
    CpName_(coeffs_.getOrDefault<word>("Cp", "Cp")),
    UName_(coeffs_.getOrDefault<word>("U", "U")),
    phiName_(coeffs_.getOrDefault<word>("phi", "phi")),
    Cu_(coeffs_.getOrDefault<scalar>("Cu", 1e6)),
    q_(coeffs_.getOrDefault<scalar>("q", 1e-3)),
    beta_(coeffs_.get<scalar>("beta")),
    alpha1_
    (
        IOobject
        (
            IOobject::scopedName(name_, "alpha1"),
            mesh.time().timeName(),
            mesh,
            IOobject::READ_IF_PRESENT,
            IOobject::AUTO_WRITE,
            IOobject::REGISTER
        ),
        mesh,
        dimensionedScalar(dimless, Zero),
        fvPatchFieldBase::zeroGradientType()
    ),
    curTimeIndex_(-1),
    deltaT_(cells_.size(), 0)
{
    fieldNames_.resize(2);
    fieldNames_[0] = UName_;

    switch (mode_)
    {
        case mdThermo:
        {
            const auto& thermo =
                mesh_.lookupObject<basicThermo>(basicThermo::dictName);
            fieldNames_[1] = thermo.he().name();
            break;
        }
        case mdLookup:
        {
            fieldNames_[1] = TName_;
            break;
        }
        default:
        {
            FatalErrorInFunction
                << "Unhandled thermo mode: " << thermoModeTypeNames_[mode_]
                << abort(FatalError);
        }
    }

    // Initialize alpha1 cleanly from initial T field (critical for molten-start casting!)
    if (!alpha1_.typeHeaderOk<volScalarField>(true))
    {
        if (mesh_.foundObject<volScalarField>(TName_))
        {
            const auto& T = mesh_.lookupObject<volScalarField>(TName_);
            forAll(cells_, i)
            {
                const label celli = cells_[i];
                alpha1_[celli] = fLiqTarget(T[celli]);
            }
            alpha1_.correctBoundaryConditions();
            alpha1_.oldTime() = alpha1_;
            Info<< type() << ": initialized " << alpha1_.name()
                << " from T (min/max = " << gMin(alpha1_) << "/" << gMax(alpha1_) << ")"
                << endl;
        }
    }

    fv::option::resetApplied();
}


void Foam::fv::alloySolidificationSource::addSup
(
    fvMatrix<scalar>& eqn,
    const label fieldi
)
{
    apply(geometricOneField(), eqn);
}


void Foam::fv::alloySolidificationSource::addSup
(
    const volScalarField& rho,
    fvMatrix<scalar>& eqn,
    const label fieldi
)
{
    apply(rho, eqn);
}


void Foam::fv::alloySolidificationSource::addSup
(
    fvMatrix<vector>& eqn,
    const label fieldi
)
{
    const volScalarField Cp(this->Cp());
    update(Cp);

    const vector& g = meshObjects::gravity::New(mesh_.time()).value();

    scalarField& Sp = eqn.diag();
    vectorField& Su = eqn.source();
    const scalarField& V = mesh_.V();

    forAll(cells_, i)
    {
        const label celli = cells_[i];
        const scalar Vc = V[celli];
        const scalar alpha1c = alpha1_[celli];

        const scalar S = -Cu_*sqr(1.0 - alpha1c)/(pow3(alpha1c) + q_);
        const vector Sb(rhoRef_*g*beta_*deltaT_[i]);

        Sp[celli] += Vc*S;
        Su[celli] += Vc*Sb;
    }
}


void Foam::fv::alloySolidificationSource::addSup
(
    const volScalarField& rho,
    fvMatrix<vector>& eqn,
    const label fieldi
)
{
    addSup(eqn, fieldi);
}


bool Foam::fv::alloySolidificationSource::read(const dictionary& dict)
{
    if (fv::cellSetOption::read(dict))
    {
        coeffs_.readEntry("Tliq", Tliq_);
        coeffs_.readEntry("Teut", Teut_);
        coeffs_.readEntry("Tsol", Tsol_);
        coeffs_.readIfPresent("fEut", fEut_);
        coeffs_.readEntry("L", L_);
        coeffs_.readIfPresent("relax", relax_);
        thermoModeTypeNames_.readEntry("thermoMode", coeffs_, mode_);
        coeffs_.readEntry("rhoRef", rhoRef_);
        coeffs_.readIfPresent("T", TName_);
        coeffs_.readIfPresent("U", UName_);
        coeffs_.readIfPresent("Cu", Cu_);
        coeffs_.readIfPresent("q", q_);
        coeffs_.readEntry("beta", beta_);
        return true;
    }
    return false;
}

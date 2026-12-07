#!/usr/bin/env python3
"""
Phase 1: Experimental Validation of OpenFOAM v2606 chtMultiRegionFoam +
custom liballoySolidification.so against Santamaria et al. (2022)
A356.2 metallic-die cylindrical test castings (D = H = 24, 36, 48, 60, 72 mm).

Geometry: 5-degree axisymmetric wedge of cylinder (metal, fluid) inside
          an H13 steel permanent die (mold, solid) with interfacial HTC.
"""

import argparse
import csv
import math
import os
import shutil
import subprocess
import time
from pathlib import Path


SANTAMARIA_EXP = {
    24: {"t_Al": 2.8, "t_SL": 10.7, "t_SL_sd": 1.8, "CR": 5.0, "SDAS": 22.9},
    36: {"t_Al": 6.0, "t_SL": 22.9, "t_SL_sd": 2.3, "CR": 2.2, "SDAS": 28.3},
    48: {"t_Al": 7.7, "t_SL": 31.9, "t_SL_sd": 5.2, "CR": 1.7, "SDAS": 30.4},
    60: {"t_Al": 9.4, "t_SL": 48.7, "t_SL_sd": 3.9, "CR": 1.0, "SDAS": 36.7},
    72: {"t_Al": 9.9, "t_SL": 68.2, "t_SL_sd": 4.7, "CR": 0.7, "SDAS": 42.2},
}


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8")


def build_cylinder_case(
    case_dir: Path,
    diam_mm: float,
    T_pour_C: float = 705.0,
    T_mold_C: float = 350.0,
    h_htc: float = 3500.0,
    h_cool: float = 4000.0,
    T_cool_C: float = 40.0,
    mold_wall_mm: float = 12.0,
    kappa_mold: float = 42.0,
    end_time: float = 120.0,
):
    if case_dir.exists():
        shutil.rmtree(case_dir)
    case_dir.mkdir(parents=True)

    R = (diam_mm * 0.5) * 1e-3
    H = diam_mm * 1e-3
    W = mold_wall_mm * 1e-3
    r0 = 0.0002  # 0.2 mm symmetry axis cutout -> pure hex cells, zero collapsed edges
    R_out = R + W
    z_bot = -W
    z_top = H

    # 5-degree axisymmetric wedge around Z-axis (y = +/- x * tan(2.5 deg))
    ang = math.radians(2.5)
    t = math.tan(ang)

    # Radial & axial cell counts (~1.5 mm resolution in metal, ~2.5 mm in mold)
    nr_m = max(12, int(round(R / 0.0015)))
    nz_m = max(20, int(round(H / 0.0015)))
    nr_d = max(10, int(round(W / 0.0025)))
    nz_d = max(10, int(round(W / 0.0025)))

    # 12 vertices on front (-y) and back (+y) wedge planes:
    # r levels: r0, R, R_out (3)
    # z levels: z_bot, 0, z_top (3) -> 9 points per wedge plane = 18 vertices total
    # Indexing: front plane (y < 0): 0..8, back plane (y > 0): 9..17
    # For each plane:
    #   z_bot: 0(r0), 1(R), 2(R_out)
    #   z=0  : 3(r0), 4(R), 5(R_out)
    #   z_top: 6(r0), 7(R), 8(R_out)
    r_vals = [r0, R, R_out]
    z_vals = [z_bot, 0.0, z_top]

    verts = []
    for sign in (-1.0, 1.0):
        for zv in z_vals:
            for rv in r_vals:
                yv = sign * rv * t
                verts.append(f"    ({rv:.8g} {yv:.8g} {zv:.8g})")
    verts_str = "\n".join(verts)

    # 4 blocks (cellZones: metal = top-left; mold = bottom-left, bottom-right, top-right)
    # OpenFOAM hex vertex order (right-hand rule):
    # (x0,y0,z0) (x1,y0,z0) (x1,y1,z0) (x0,y1,z0)  (x0,y0,z1) (x1,y0,z1) (x1,y1,z1) (x0,y1,z1)
    # Here y0 = front (-y, 0..8), y1 = back (+y, 9..17)
    def hex_block(i00, i10, i01, i11, zone, nx, nz):
        # i00=(r_a, z_a), i10=(r_b, z_a), i01=(r_a, z_b), i11=(r_b, z_b) on front plane
        return (
            f"    hex ({i00} {i10} {i10+9} {i00+9} {i01} {i11} {i11+9} {i01+9}) "
            f"{zone} ({nx} 1 {nz}) simpleGrading (1 1 1)"
        )

    blocks_str = "\n".join([
        hex_block(0, 1, 3, 4, "mold",  nr_m, nz_d),
        hex_block(1, 2, 4, 5, "mold",  nr_d, nz_d),
        hex_block(4, 5, 7, 8, "mold",  nr_d, nz_m),
        hex_block(3, 4, 6, 7, "metal", nr_m, nz_m),
    ])

    blockMeshDict = f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

scale 1;

vertices
(
{verts_str}
);

blocks
(
{blocks_str}
);

edges ( );

boundary
(
    wedgeFront
    {{
        type wedge;
        faces
        (
            (0 1 4 3)
            (1 2 5 4)
            (4 5 8 7)
            (3 4 7 6)
        );
    }}
    wedgeBack
    {{
        type wedge;
        faces
        (
            (9 12 13 10)
            (10 13 14 11)
            (13 16 17 14)
            (12 15 16 13)
        );
    }}
    axis
    {{
        type symmetry;
        faces
        (
            (0 3 12 9)
            (3 6 15 12)
        );
    }}
    moldOuter
    {{
        type wall;
        faces
        (
            (0 9 10 1)
            (1 10 11 2)
            (2 11 14 5)
            (5 14 17 8)
            (7 8 17 16)
        );
    }}
    metalTop
    {{
        type wall;
        faces
        (
            (6 7 16 15)
        );
    }}
);

mergePatchPairs ( );
"""
    write_text(case_dir / "system/blockMeshDict", blockMeshDict)

    write_text(case_dir / "constant/regionProperties", """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      regionProperties;
}

regions
(
    fluid       (metal)
    solid       (mold)
);
""")

    write_text(case_dir / "constant/g", """
FoamFile
{
    version     2.0;
    format      ascii;
    class       uniformDimensionedVectorField;
    object      g;
}
dimensions      [0 1 -2 0 0 0 0];
value           (0 0 -9.81);
""")

    # Probe position: exact geometric center of cylinder (r ~ 0.001 m, y = 0, z = H/2)
    z_mid = H * 0.5
    r_probe = max(r0 + 0.0005, 0.0008)
    write_text(case_dir / "system/controlDict", f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}

libs            ("liballoySolidification.so");

application     chtMultiRegionFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          0.02;
writeControl    adjustableRunTime;
writeInterval   10;
purgeWrite      0;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

adjustTimeStep  yes;
maxCo           0.5;
maxDi           5000.0;
maxDeltaT       0.15;

functions
{{
    centerTC
    {{
        type            probes;
        libs            (sampling);
        region          metal;
        writeControl    timeStep;
        writeInterval   1;
        fields          (T a356Solidification:alpha1);
        probeLocations
        (
            ({r_probe:.6f} 0 {z_mid:.6f})
        );
    }}
}}
""")

    # Global fvSchemes & fvSolution (needed by splitMeshRegions/chtMultiRegionFoam)
    write_text(case_dir / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")

    write_text(case_dir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
PIMPLE
{
    nOuterCorrectors    4;
    nCorrectors         1;
    nNonOrthogonalCorrectors 0;
}
""")

    # ---------------- METAL (FLUID REGION) ----------------
    # A356: rho=2480, Cp=1084, mu=1.58e-3 (Carlson 2009), kappa=120 -> Pr=Cp*mu/kappa=0.014273
    write_text(case_dir / "constant/metal/thermophysicalProperties", """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      thermophysicalProperties;
}

thermoType
{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}

mixture
{
    specie
    {
        molWeight   27.0;
    }
    transport
    {
        mu          1.58e-3;
        Pr          0.014273;
    }
    thermodynamics
    {
        Hf          0;
        Cp          1084;
    }
    equationOfState
    {
        rho         2480;
    }
}
""")

    write_text(case_dir / "constant/metal/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""")

    write_text(case_dir / "constant/metal/g", """
FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }
dimensions      [0 1 -2 0 0 0 0];
value           (0 0 -9.81);
""")

    # Custom A356 two-stage solidification fvOption
    write_text(case_dir / "system/metal/fvOptions", """
FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvOptions;
}

a356Solidification
{
    type            alloySolidificationSource;
    active          on;

    alloySolidificationSourceCoeffs
    {
        selectionMode   all;
        Tliq            889.15;   // 616.0 C (Carlson & Beckermann 2009)
        Teut            838.15;   // 565.0 C (Santamaria 2022 eutectic arrest)
        Tsol            823.85;   // 550.7 C (Carlson & Beckermann 2009)
        fEut            0.48;     // Al-7Si Scheil eutectic liquid fraction
        L               397500;   // A356 latent heat of fusion [J/kg]
        relax           0.6;
        thermoMode      thermo;
        rhoRef          2480;
        beta            1.2e-4;   // Liquid Al thermal expansion [1/K]
        Cu              1e6;      // Mushy-zone Darcy constant
        q               1e-3;
    }
}
""")

    write_text(case_dir / "system/metal/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss upwind;
    div(phi,h)      bounded Gauss upwind;
    div(phi,K)      bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")

    write_text(case_dir / "system/metal/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    p_rgh
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-07;
        relTol          0.01;
    }
    p_rghFinal
    {
        $p_rgh;
        relTol          0;
    }
    "rho.*"
    {
        $p_rgh;
        tolerance       1e-06;
        relTol          0;
    }
    "(U|h)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-06;
        relTol          0.05;
    }
    "(U|h)Final"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-06;
        relTol          0;
    }
}
PIMPLE
{
    momentumPredictor no;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
    pRefCell        0;
    pRefValue       1e5;
}
relaxationFactors
{
    equations
    {
        U   0.7;
        h   0.9;
    }
}
""")

    # ---------------- MOLD (SOLID REGION: METALLIC DIE) ----------------
    write_text(case_dir / "constant/mold/thermophysicalProperties", f"""
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      thermophysicalProperties;
}}

thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight   55.8;
    }}
    transport
    {{
        kappa       {kappa_mold:.4g};
    }}
    thermodynamics
    {{
        Hf          0;
        Cp          560;
    }}
    equationOfState
    {{
        rho         7800;
    }}
}}
""")

    write_text(case_dir / "system/mold/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")

    write_text(case_dir / "system/mold/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    h
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-07;
        relTol          0.01;
    }
    hFinal
    {
        $h;
        relTol          0;
    }
}
PIMPLE
{
    nNonOrthogonalCorrectors 0;
}
""")

    # ---------------- INITIAL & BOUNDARY FIELDS ----------------
    T_pour_K = T_pour_C + 273.15
    T_mold_K = T_mold_C + 273.15
    T_cool_K = T_cool_C + 273.15
    # Contact resistance R_c = 1 / h_htc = thickness / kappa -> thickness = 0.001 m, kappa = h_htc * 0.001
    # Note: OpenFOAM applies thicknessLayers on BOTH sides if specified on both patches!
    # So put full resistance on metal_to_mold ONLY (or half on each). Putting full on metal_to_mold is exact.
    kappa_layer = h_htc * 0.001

    write_text(case_dir / "0/metal/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_pour_K:.2f};
boundaryField
{{
    wedgeFront  {{ type wedge; }}
    wedgeBack   {{ type wedge; }}
    axis        {{ type symmetry; }}
    metalTop
    {{
        type            externalWallHeatFluxTemperature;
        mode            coefficient;
        h               uniform 25.0;
        Ta              uniform 300.0;
        kappaMethod     fluidThermo;
        value           uniform {T_pour_K:.2f};
    }}
    metal_to_mold
    {{
        type            compressible::turbulentTemperatureRadCoupledMixed;
        Tnbr            T;
        kappaMethod     fluidThermo;
        thicknessLayers (0.001);
        kappaLayers     ({kappa_layer:.6g});
        value           uniform {T_pour_K:.2f};
    }}
}}
""")

    write_text(case_dir / "0/metal/U", """
FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    wedgeFront    { type wedge; }
    wedgeBack     { type wedge; }
    axis          { type symmetry; }
    metalTop      { type slip; }
    metal_to_mold { type noSlip; }
}
""")

    write_text(case_dir / "0/metal/p_rgh", """
FoamFile { version 2.0; format ascii; class volScalarField; object p_rgh; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    wedgeFront    { type wedge; }
    wedgeBack     { type wedge; }
    axis          { type symmetry; }
    metalTop      { type fixedFluxPressure; value uniform 1e5; }
    metal_to_mold { type fixedFluxPressure; value uniform 1e5; }
}
""")

    write_text(case_dir / "0/metal/p", """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    wedgeFront    { type wedge; }
    wedgeBack     { type wedge; }
    axis          { type symmetry; }
    metalTop      { type calculated; value uniform 1e5; }
    metal_to_mold { type calculated; value uniform 1e5; }
}
""")

    write_text(case_dir / "0/mold/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_mold_K:.2f};
boundaryField
{{
    wedgeFront  {{ type wedge; }}
    wedgeBack   {{ type wedge; }}
    axis        {{ type symmetry; }}
    moldOuter
    {{
        type            externalWallHeatFluxTemperature;
        mode            coefficient;
        h               uniform {h_cool:.6g};
        Ta              uniform {T_cool_K:.2f};
        kappaMethod     solidThermo;
        value           uniform {T_mold_K:.2f};
    }}
    mold_to_metal
    {{
        type            compressible::turbulentTemperatureRadCoupledMixed;
        Tnbr            T;
        kappaMethod     solidThermo;
        thicknessLayers (0.001);
        kappaLayers     ({kappa_layer:.6g});
        value           uniform {T_mold_K:.2f};
    }}
}}
""")

    write_text(case_dir / "0/mold/p", """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    wedgeFront    { type wedge; }
    wedgeBack     { type wedge; }
    axis          { type symmetry; }
    moldOuter     { type zeroGradient; }
    mold_to_metal { type zeroGradient; }
}
""")

    # Dummy 0/T so splitMeshRegions runs cleanly without complaining
    write_text(case_dir / "0/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_mold_K:.2f};
boundaryField
{{
    wedgeFront  {{ type wedge; }}
    wedgeBack   {{ type wedge; }}
    axis        {{ type symmetry; }}
    moldOuter   {{ type zeroGradient; }}
    metalTop    {{ type zeroGradient; }}
}}
""")


def parse_cooling_curve(case_dir: Path):
    probe_file = case_dir / "postProcessing/centerTC/metal/0/T"
    if not probe_file.exists():
        # OpenFOAM may put probes directly under postProcessing/centerTC/0/T
        alt = case_dir / "postProcessing/centerTC/0/T"
        if alt.exists():
            probe_file = alt
        else:
            raise FileNotFoundError(f"Probe file not found in {case_dir}/postProcessing/centerTC")

    times, temps_C = [], []
    with probe_file.open() as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                times.append(float(parts[0]))
                temps_C.append(float(parts[1]) - 273.15)

    def crossing_time(T_target):
        for i in range(1, len(times)):
            if temps_C[i - 1] >= T_target >= temps_C[i]:
                frac = (temps_C[i - 1] - T_target) / max(temps_C[i - 1] - temps_C[i], 1e-12)
                return times[i - 1] + frac * (times[i] - times[i - 1])
        return float("nan")

    # Santamaria definitions: T_Al = 616 C, T_Eut end-of-eutectic / solidus = 550.7 C
    # Note: In Santamaria Table 4, t_Eut is the end of the eutectic arrest (solidification completion)
    t_Al = crossing_time(616.0)
    t_Eut_start = crossing_time(565.0)
    t_Sol = crossing_time(550.7)
    t_SL = t_Sol - t_Al if not (math.isnan(t_Al) or math.isnan(t_Sol)) else float("nan")
    CR = (616.0 - 550.7) / t_SL if t_SL > 0 else float("nan")
    SDAS_tSL = 10.314 * (t_SL ** 0.326) if t_SL > 0 else float("nan")
    SDAS_CR = 37.271 * (CR ** (-0.320)) if CR > 0 else float("nan")

    return {
        "t_end": times[-1],
        "T_end_C": temps_C[-1],
        "t_Al_s": t_Al,
        "t_Eut_start_s": t_Eut_start,
        "t_Sol_s": t_Sol,
        "t_SL_s": t_SL,
        "CR_C_s": CR,
        "SDAS_tSL_um": SDAS_tSL,
        "SDAS_CR_um": SDAS_CR,
    }


def run_cmd(cmd, cwd):
    res = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"\n[ERROR] Command failed: {cmd}")
        if ">" in cmd:
            log_name = cmd.split(">")[1].strip().split()[0]
            lp = Path(cwd) / log_name
            if lp.exists():
                print(lp.read_text(errors="ignore")[-2000:])
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"Command failed: {cmd}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/openfoam_casting/phase1_cylinders"))
    ap.add_argument("--diams", nargs="+", type=int, default=[24, 36, 48, 60, 72])
    ap.add_argument("--T-pour", type=float, default=705.0)
    ap.add_argument("--T-mold", type=float, default=150.0)
    ap.add_argument("--h-htc", type=float, default=3500.0)
    ap.add_argument("--h-cool", type=float, default=4000.0)
    ap.add_argument("--mold-wall", type=float, default=12.0)
    ap.add_argument("--kappa-mold", type=float, default=42.0)
    ap.add_argument("--end-time", type=float, default=110.0)
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Santamaria (2022) Cylinder Validation | "
        f"T_pour={args.T_pour}C, T_mold={args.T_mold}C, h_htc={args.h_htc}, h_cool={args.h_cool}, wall={args.mold_wall}mm ==="
    )
    print(f"{'Diam':>6s} | {'t_Al':>6s} {'(exp)':>5s} | {'t_SL sim':>8s} {'(exp)':>12s} | {'CR sim':>6s} {'(exp)':>5s} | {'SDAS sim':>8s} {'(exp)':>7s} | {'Wall':>5s}")
    print("-" * 92)

    for d in args.diams:
        case_dir = work / f"cyl_D{d}mm"
        t0 = time.time()
        build_cylinder_case(
            case_dir,
            diam_mm=float(d),
            T_pour_C=args.T_pour,
            T_mold_C=args.T_mold,
            h_htc=args.h_htc,
            h_cool=args.h_cool,
            mold_wall_mm=args.mold_wall,
            kappa_mold=args.kappa_mold,
            end_time=max(args.end_time, 2.2 * SANTAMARIA_EXP[d]["t_SL"] + 30.0),
        )
        run_cmd("blockMesh > log.blockMesh 2>&1", case_dir)
        # Preserve our exact 0/metal and 0/mold files across splitMeshRegions
        shutil.copytree(case_dir / "0/metal", case_dir / "0_bak_metal")
        shutil.copytree(case_dir / "0/mold", case_dir / "0_bak_mold")
        run_cmd("splitMeshRegions -cellZones -overwrite > log.splitMeshRegions 2>&1", case_dir)
        shutil.rmtree(case_dir / "0/metal", ignore_errors=True)
        shutil.rmtree(case_dir / "0/mold", ignore_errors=True)
        shutil.move(str(case_dir / "0_bak_metal"), str(case_dir / "0/metal"))
        shutil.move(str(case_dir / "0_bak_mold"), str(case_dir / "0/mold"))
        (case_dir / "0/T").unlink(missing_ok=True)

        run_cmd("chtMultiRegionFoam > log.chtMultiRegionFoam 2>&1", case_dir)
        wall = time.time() - t0
        m = parse_cooling_curve(case_dir)
        exp = SANTAMARIA_EXP[d]
        print(
            f"D={d:2d}mm | {m['t_Al_s']:5.1f}s ({exp['t_Al']:4.1f}) | "
            f"{m['t_SL_s']:7.2f}s ({exp['t_SL']:4.1f}+/-{exp['t_SL_sd']:3.1f}) | "
            f"{m['CR_C_s']:6.2f} ({exp['CR']:4.1f}) | "
            f"{m['SDAS_tSL_um']:7.2f}u ({exp['SDAS']:4.1f}u) | {wall:4.1f}s"
        )


if __name__ == "__main__":
    main()

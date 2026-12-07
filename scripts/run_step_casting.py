#!/usr/bin/env python3
"""
Phase 2: 3D Upward-Expanding 4-Step A356 Permanent-Mold Casting
         (Coupled VOF Filling -> Conjugate Solidification)

Geometry (half-symmetry at Y = 0, full width 40 mm, surrounded by 20 mm H13 die):
  Bottom-gated at z = 0 (ingate x=0..12mm, y=0..12mm), rising vertically upward:
    Step 1 (z =   0.. 40 mm): x = 0..12 mm  (12 mm thin section — gate entry)
    Step 2 (z =  40.. 80 mm): x = 0..24 mm  (24 mm section)
    Step 3 (z =  80..120 mm): x = 0..36 mm  (36 mm section)
    Step 4 (z = 120..160 mm): x = 0..48 mm  (48 mm thick top section, top vent z=160mm)
  Every step expansion faces UPWARD -> zero trapped air pockets, 99%+ clean fill,
  realistic bottom-gated directional solidification & Rayleigh-Benard convection!

LF mode: Instant-fill chtMultiRegionFoam + liballoySolidification.so (uniform T_pour)
HF mode: Stage 1 compressibleInterFoam (VOF bottom filling, wall HTC = 1350)
         -> exact 1-to-1 cell transfer of T(x, t_fill)
         -> Stage 2 chtMultiRegionFoam + liballoySolidification.so + buoyancy
"""

import argparse
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path


def write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.lstrip("\n"), encoding="utf-8")


def run_cmd(cmd: str, cwd: Path):
    res = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"\n[ERROR] Failed: {cmd} (in {cwd})")
        if ">" in cmd:
            log_name = cmd.split(">")[1].strip().split()[0]
            lp = cwd / log_name
            if lp.exists():
                print(lp.read_text(errors="ignore")[-2500:])
        print(res.stdout[-1500:])
        print(res.stderr[-1500:])
        raise RuntimeError(f"Command failed: {cmd}")
    return res


def build_cht_step_mesh_dict(dx_mm: float = 3.0) -> str:
    """
    Structured multi-block blockMeshDict for 88 x 40 x 200 mm
      X: [-0.020, 0.000, 0.012, 0.024, 0.036, 0.048, 0.068] (6 intervals, 7 planes)
      Y: [ 0.000, 0.012, 0.020, 0.040]                      (3 intervals, 4 planes)
      Z: [-0.020, 0.000, 0.040, 0.080, 0.120, 0.160, 0.180] (6 intervals, 7 planes)
    """
    xs = [-0.020, 0.000, 0.012, 0.024, 0.036, 0.048, 0.068]
    ys = [0.000, 0.012, 0.020, 0.040]
    zs = [-0.020, 0.000, 0.040, 0.080, 0.120, 0.160]

    dx = dx_mm * 1e-3
    nx_list = [max(3, int(round((xs[i + 1] - xs[i]) / dx))) for i in range(6)]
    ny_list = [max(3, int(round((ys[j + 1] - ys[j]) / dx))) for j in range(3)]
    nz_list = [max(4, int(round((zs[k + 1] - zs[k]) / dx))) for k in range(5)]
    # Slightly coarser outer 20 mm mold walls (conformal match at interfaces)
    m_n = max(5, int(round(0.020 / (1.3 * dx))))
    nx_list[0] = m_n
    nx_list[5] = m_n
    ny_list[2] = m_n
    nz_list[0] = m_n

    def vid(i, j, k):
        return k * (7 * 4) + j * 7 + i

    verts = []
    for k, zv in enumerate(zs):
        for j, yv in enumerate(ys):
            for i, xv in enumerate(xs):
                verts.append(f"    ({xv:.6f} {yv:.6f} {zv:.6f})")

    # Upward-expanding steps (open riser top at z=160mm):
    # Step 1 (iz=1, z=0..40mm)   : ix in {1}         (x=0..12mm)
    # Step 2 (iz=2, z=40..80mm)  : ix in {1,2}       (x=0..24mm)
    # Step 3 (iz=3, z=80..120mm) : ix in {1,2,3}     (x=0..36mm)
    # Step 4 (iz=4, z=120..160mm): ix in {1,2,3,4}   (x=0..48mm)
    max_ix_for_iz = {1: 1, 2: 2, 3: 3, 4: 4}

    def is_metal(ix, iy, iz):
        return (iz in max_ix_for_iz) and (iy in (0, 1)) and (1 <= ix <= max_ix_for_iz[iz])

    blocks = []
    sym_faces = []
    outer_faces = []
    metal_top_faces = []

    for iz in range(5):
        for iy in range(3):
            for ix in range(6):
                metal_blk = is_metal(ix, iy, iz)
                zone = "metal" if metal_blk else "mold"
                v0 = vid(ix, iy, iz)
                v1 = vid(ix + 1, iy, iz)
                v2 = vid(ix + 1, iy + 1, iz)
                v3 = vid(ix, iy + 1, iz)
                v4 = vid(ix, iy, iz + 1)
                v5 = vid(ix + 1, iy, iz + 1)
                v6 = vid(ix + 1, iy + 1, iz + 1)
                v7 = vid(ix, iy + 1, iz + 1)
                blocks.append(
                    f"    hex ({v0} {v1} {v2} {v3} {v4} {v5} {v6} {v7}) {zone} "
                    f"({nx_list[ix]} {ny_list[iy]} {nz_list[iz]}) simpleGrading (1 1 1)"
                )

                if iy == 0:
                    sym_faces.append(f"            ({v0} {v1} {v5} {v4})")
                if iy == 2:
                    outer_faces.append(f"            ({v3} {v7} {v6} {v2})")
                if ix == 0:
                    outer_faces.append(f"            ({v0} {v4} {v7} {v3})")
                if ix == 5:
                    outer_faces.append(f"            ({v1} {v2} {v6} {v5})")
                if iz == 0:
                    outer_faces.append(f"            ({v0} {v3} {v2} {v1})")
                if iz == 4:
                    if metal_blk:
                        metal_top_faces.append(f"            ({v4} {v5} {v6} {v7})")
                    else:
                        outer_faces.append(f"            ({v4} {v5} {v6} {v7})")

    return f"""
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
{chr(10).join(verts)}
);

blocks
(
{chr(10).join(blocks)}
);

edges ( );

boundary
(
    symY0
    {{
        type symmetryPlane;
        faces
        (
{chr(10).join(sym_faces)}
        );
    }}
    moldOuter
    {{
        type wall;
        faces
        (
{chr(10).join(outer_faces)}
        );
    }}
    metalTop
    {{
        type wall;
        faces
        (
{chr(10).join(metal_top_faces)}
        );
    }}
);

mergePatchPairs ( );
"""


def build_cht_case(
    cht_dir: Path,
    T_pour_C: float,
    T_mold_C: float,
    dx_mm: float = 3.0,
    h_htc: float = 1350.0,
    h_cool: float = 1500.0,
    T_cool_C: float = 40.0,
    end_time: float = 95.0,
    write_interval: float = 2.0,
    buoyancy: bool = True,
    n_procs: int = 1,
):
    if cht_dir.exists():
        shutil.rmtree(cht_dir)
    cht_dir.mkdir(parents=True)

    write_text(cht_dir / "system/blockMeshDict", build_cht_step_mesh_dict(dx_mm))

    write_text(cht_dir / "constant/regionProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object regionProperties; }
regions
(
    fluid       (metal)
    solid       (mold)
);
""")

    write_text(cht_dir / "constant/g", """
FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }
dimensions      [0 1 -2 0 0 0 0];
value           (0 0 -9.81);
""")

    # 4 virtual thermocouples at exact step centers on symmetry plane (y=0.001)
    # TC1 (12mm): (0.006, 0.001, 0.020)
    # TC2 (24mm): (0.012, 0.001, 0.060)
    # TC3 (36mm): (0.018, 0.001, 0.100)
    # TC4 (48mm): (0.024, 0.001, 0.140)
    write_text(cht_dir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
libs            ("liballoySolidification.so");
application     chtMultiRegionFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          0.05;
writeControl    adjustableRunTime;
writeInterval   {write_interval};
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
maxDeltaT       0.25;

functions
{{
    stepTCs
    {{
        type            probes;
        libs            (sampling);
        region          metal;
        writeControl    timeStep;
        writeInterval   1;
        fields          (T a356Solidification:alpha1);
        probeLocations
        (
            (0.006 0.001 0.020)
            (0.012 0.001 0.060)
            (0.018 0.001 0.100)
            (0.024 0.001 0.140)
        );
    }}
}}
""")

    write_text(cht_dir / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")

    write_text(cht_dir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
PIMPLE
{
    nOuterCorrectors    4;
    nCorrectors         1;
    nNonOrthogonalCorrectors 0;
}
""")

    write_text(cht_dir / "system/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {n_procs};
method scotch;
""")

    # --- METAL REGION ---
    write_text(cht_dir / "constant/metal/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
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
    specie          { molWeight 27.0; }
    transport       { mu 1.58e-3; Pr 0.014273; }
    thermodynamics  { Hf 0; Cp 1084; }
    equationOfState { rho 2480; }
}
""")
    write_text(cht_dir / "constant/metal/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""")
    write_text(cht_dir / "constant/metal/g", """
FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }
dimensions      [0 1 -2 0 0 0 0];
value           (0 0 -9.81);
""")

    beta_val = 1.2e-4 if buoyancy else 0.0
    write_text(cht_dir / "system/metal/fvOptions", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object fvOptions; }}
a356Solidification
{{
    type            alloySolidificationSource;
    active          on;
    alloySolidificationSourceCoeffs
    {{
        selectionMode   all;
        Tliq            889.15;
        Teut            838.15;
        Tsol            823.85;
        fEut            0.48;
        L               397500;
        relax           0.6;
        thermoMode      thermo;
        rhoRef          2480;
        beta            {beta_val:.6g};
        Cu              1e6;
        q               1e-3;
    }}
}}
""")
    write_text(cht_dir / "system/metal/fvSchemes", """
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
    write_text(cht_dir / "system/metal/fvSolution", """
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
    write_text(cht_dir / "system/metal/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {n_procs};
method scotch;
""")

    # --- MOLD REGION (H13 STEEL DIE) ---
    write_text(cht_dir / "constant/mold/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
thermoType
{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}
mixture
{
    specie          { molWeight 55.8; }
    transport       { kappa 28.0; }
    thermodynamics  { Hf 0; Cp 560; }
    equationOfState { rho 7800; }
}
""")
    write_text(cht_dir / "system/mold/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")
    write_text(cht_dir / "system/mold/fvSolution", """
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
PIMPLE { nNonOrthogonalCorrectors 0; }
""")
    write_text(cht_dir / "system/mold/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {n_procs};
method scotch;
""")

    # --- FIELDS ---
    T_pour_K = T_pour_C + 273.15
    T_mold_K = T_mold_C + 273.15
    T_cool_K = T_cool_C + 273.15
    kappa_layer = h_htc * 0.001

    write_text(cht_dir / "0/metal/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_pour_K:.2f};
boundaryField
{{
    symY0         {{ type symmetryPlane; }}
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
    write_text(cht_dir / "0/metal/U", """
FoamFile { version 2.0; format ascii; class volVectorField; object U; }
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{
    symY0         { type symmetryPlane; }
    metalTop      { type slip; }
    metal_to_mold { type noSlip; }
}
""")
    write_text(cht_dir / "0/metal/p_rgh", """
FoamFile { version 2.0; format ascii; class volScalarField; object p_rgh; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    symY0         { type symmetryPlane; }
    metalTop      { type fixedFluxPressure; value uniform 1e5; }
    metal_to_mold { type fixedFluxPressure; value uniform 1e5; }
}
""")
    write_text(cht_dir / "0/metal/p", """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    symY0         { type symmetryPlane; }
    metalTop      { type calculated; value uniform 1e5; }
    metal_to_mold { type calculated; value uniform 1e5; }
}
""")
    write_text(cht_dir / "0/mold/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_mold_K:.2f};
boundaryField
{{
    symY0         {{ type symmetryPlane; }}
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
    write_text(cht_dir / "0/mold/p", """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    symY0         { type symmetryPlane; }
    moldOuter     { type zeroGradient; }
    mold_to_metal { type zeroGradient; }
}
""")
    write_text(cht_dir / "0/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_mold_K:.2f};
boundaryField
{{
    symY0     {{ type symmetryPlane; }}
    moldOuter {{ type zeroGradient; }}
    metalTop  {{ type zeroGradient; }}
}}
""")

    run_cmd("blockMesh > log.blockMesh 2>&1", cht_dir)
    shutil.copytree(cht_dir / "0/metal", cht_dir / "0_bak_metal")
    shutil.copytree(cht_dir / "0/mold", cht_dir / "0_bak_mold")
    run_cmd("splitMeshRegions -cellZones -overwrite > log.splitMeshRegions 2>&1", cht_dir)
    shutil.rmtree(cht_dir / "0/metal", ignore_errors=True)
    shutil.rmtree(cht_dir / "0/mold", ignore_errors=True)
    shutil.move(str(cht_dir / "0_bak_metal"), str(cht_dir / "0/metal"))
    shutil.move(str(cht_dir / "0_bak_mold"), str(cht_dir / "0/mold"))
    (cht_dir / "0/T").unlink(missing_ok=True)


def build_and_run_vof_fill(
    fill_dir: Path,
    cht_metal_mesh: Path,
    T_pour_C: float,
    T_mold_C: float,
    v_gate: float,
    h_htc: float = 1350.0,
    n_procs: int = 1,
    n_frames: int = 6,
    reconstruct_all: bool = False,
):
    """
    Stage 1: Non-isothermal VOF bottom-gated upward filling (compressibleInterFoam)
    on the EXACT 1-to-1 metal polyMesh.
      - Inlet: bottom z=0, x=0..12mm, y=0..12mm (U = (0 0 v_gate))
      - Vent:  top z=160mm, x=0..48mm, y=0..20mm (air exits cleanly upward!)
    """
    if fill_dir.exists():
        shutil.rmtree(fill_dir)
    fill_dir.mkdir(parents=True)

    shutil.copytree(cht_metal_mesh, fill_dir / "constant/polyMesh")

    bfile = fill_dir / "constant/polyMesh/boundary"
    btxt = bfile.read_text()
    btxt = re.sub(
        r"metal_to_mold\s*\{[^}]*\}",
        lambda m: (
            "metal_to_mold\n    {\n        type            wall;\n"
            + "\n".join(
                line for line in m.group(0).splitlines()
                if any(k in line for k in ("nFaces", "startFace"))
            )
            + "\n    }"
        ),
        btxt,
    )
    btxt = re.sub(
        r"metalTop\s*\{[^}]*\}",
        lambda m: (
            "metalTop\n    {\n        type            patch;\n"
            + "\n".join(
                line for line in m.group(0).splitlines()
                if any(k in line for k in ("nFaces", "startFace"))
            )
            + "\n    }"
        ),
        btxt,
    )
    bfile.write_text(btxt)

    # Exact half-cavity volume = 9.6e-5 m^3, bottom ingate half-area = 12mm x 12mm = 1.44e-4 m^2
    t_fill_nom = 9.6e-5 / (1.44e-4 * v_gate)
    t_end = round(1.12 * t_fill_nom, 4)
    w_int = round(t_end / float(n_frames), 5)

    write_text(fill_dir / "constant/g", """
FoamFile { version 2.0; format ascii; class uniformDimensionedVectorField; object g; }
dimensions      [0 1 -2 0 0 0 0];
value           (0 0 -9.81);
""")

    write_text(fill_dir / "constant/turbulenceProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object turbulenceProperties; }
simulationType laminar;
""")

    write_text(fill_dir / "constant/thermophysicalProperties", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties; }
phases          (metal air);
pMin            10000;
sigma
{
    type        constant;
    sigma       0.86;
}
""")

    write_text(fill_dir / "constant/thermophysicalProperties.metal", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties.metal; }
thermoType
{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectFluid;
    specie          specie;
    energy          sensibleInternalEnergy;
}
mixture
{
    specie          { molWeight 27.0; }
    equationOfState { R 3000; rho0 2480; }
    thermodynamics  { Cp 1084; Hf 0; }
    transport       { mu 1.58e-3; Pr 0.014273; }
}
""")

    write_text(fill_dir / "constant/thermophysicalProperties.air", """
FoamFile { version 2.0; format ascii; class dictionary; object thermophysicalProperties.air; }
thermoType
{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}
mixture
{
    specie          { molWeight 28.9; }
    thermodynamics  { Cp 1007; Hf 0; }
    transport       { mu 1.84e-5; Pr 0.7; }
}
""")

    # Carve bottom ingate (z=0, x=0..12mm, y=0..12mm); top open riser 'metalTop' is ALREADY a dedicated patch!
    write_text(fill_dir / "system/topoSetDict", """
FoamFile { version 2.0; format ascii; class dictionary; object topoSetDict; }
actions
(
    {
        name    inletFaces;
        type    faceSet;
        action  new;
        source  boxToFace;
        box     (-0.0005 -0.0005 -0.0005) (0.0121 0.0121 0.0005);
    }
    {
        name    inletFaces;
        type    faceSet;
        action  subset;
        source  patchToFace;
        patch   metal_to_mold;
    }
);
""")

    write_text(fill_dir / "system/createPatchDict", """
FoamFile { version 2.0; format ascii; class dictionary; object createPatchDict; }
pointSync false;
patches
(
    {
        name            inlet;
        patchInfo       { type patch; }
        constructFrom   set;
        set             inletFaces;
    }
);
""")

    write_text(fill_dir / "system/controlDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object controlDict; }}
application     compressibleInterFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {t_end};
deltaT          1e-4;
writeControl    adjustableRunTime;
writeInterval   {w_int};
purgeWrite      0;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

adjustTimeStep  yes;
maxCo           0.5;
maxAlphaCo      0.25;
maxDeltaT       5e-3;
""")

    write_text(fill_dir / "system/fvSchemes", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSchemes; }
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes
{
    div(rhoPhi,U)   Gauss upwind;
    div(phi,alpha)  Gauss vanLeer;
    div(phirb,alpha) Gauss linear;
    div(rhoPhi,T)   Gauss upwind;
    div(rhoPhi,K)   Gauss upwind;
    div(phi,p)      Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""")

    write_text(fill_dir / "system/fvSolution", """
FoamFile { version 2.0; format ascii; class dictionary; object fvSolution; }
solvers
{
    "alpha.metal.*"
    {
        nAlphaCorr      1;
        nAlphaSubCycles 2;
        cAlpha          1;
        MULESCorr       yes;
        nLimiterIter    3;
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-8;
        relTol          0;
    }
    ".*(rho|rhoFinal)" { solver diagonal; }
    "pcorr.*"
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-5;
        relTol          0;
        maxIter         100;
    }
    p_rgh
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-7;
        relTol          0.01;
    }
    p_rghFinal
    {
        $p_rgh;
        relTol          0;
    }
    U
    {
        solver          smoothSolver;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0;
        nSweeps         1;
    }
    "(T|e|h).*"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-7;
        relTol          0;
    }
}
PIMPLE
{
    momentumPredictor no;
    transonic       no;
    nOuterCorrectors 1;
    nCorrectors     2;
    nNonOrthogonalCorrectors 0;
}
""")

    write_text(fill_dir / "system/decomposeParDict", f"""
FoamFile {{ version 2.0; format ascii; class dictionary; object decomposeParDict; }}
numberOfSubdomains {n_procs};
method scotch;
""")

    run_cmd("topoSet > log.topoSet 2>&1", fill_dir)
    run_cmd("createPatch -overwrite > log.createPatch 2>&1", fill_dir)

    T_pour_K = T_pour_C + 273.15
    T_mold_K = T_mold_C + 273.15

    write_text(fill_dir / "0/alpha.metal", """
FoamFile { version 2.0; format ascii; class volScalarField; object alpha.metal; }
dimensions      [0 0 0 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    symY0         { type symmetryPlane; }
    metal_to_mold { type zeroGradient; }
    inlet         { type fixedValue; value uniform 1; }
    metalTop      { type inletOutlet; inletValue uniform 0; value uniform 0; }
}
""")
    write_text(fill_dir / "0/U", f"""
FoamFile {{ version 2.0; format ascii; class volVectorField; object U; }}
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    symY0         {{ type symmetryPlane; }}
    metal_to_mold {{ type noSlip; }}
    inlet         {{ type fixedValue; value uniform (0 0 {v_gate:.6g}); }}
    metalTop      {{ type pressureInletOutletVelocity; value uniform (0 0 0); }}
}}
""")
    write_text(fill_dir / "0/p_rgh", """
FoamFile { version 2.0; format ascii; class volScalarField; object p_rgh; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    symY0         { type symmetryPlane; }
    metal_to_mold { type fixedFluxPressure; value uniform 1e5; }
    inlet         { type fixedFluxPressure; value uniform 1e5; }
    metalTop      { type totalPressure; p0 uniform 1e5; value uniform 1e5; }
}
""")
    write_text(fill_dir / "0/p", """
FoamFile { version 2.0; format ascii; class volScalarField; object p; }
dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform 1e5;
boundaryField
{
    symY0         { type symmetryPlane; }
    metal_to_mold { type calculated; value uniform 1e5; }
    inlet         { type calculated; value uniform 1e5; }
    metalTop      { type calculated; value uniform 1e5; }
}
""")
    write_text(fill_dir / "0/T", f"""
FoamFile {{ version 2.0; format ascii; class volScalarField; object T; }}
dimensions      [0 0 0 1 0 0 0];
internalField   uniform {T_mold_K:.2f};
boundaryField
{{
    symY0         {{ type symmetryPlane; }}
    inlet         {{ type fixedValue; value uniform {T_pour_K:.2f}; }}
    metalTop      {{ type inletOutlet; inletValue uniform {T_mold_K:.2f}; value uniform {T_mold_K:.2f}; }}
    metal_to_mold
    {{
        type            externalWallHeatFluxTemperature;
        mode            coefficient;
        h               uniform {h_htc:.6g};
        Ta              uniform {T_mold_K:.2f};
        kappaMethod     fluidThermo;
        value           uniform {T_mold_K:.2f};
    }}
}}
""")

    t0 = time.time()
    if n_procs > 1:
        run_cmd("decomposePar -force > log.decompose 2>&1", fill_dir)
        run_cmd(f"mpirun -np {n_procs} compressibleInterFoam -parallel > log.fill 2>&1", fill_dir)
        rec_flag = "" if reconstruct_all else "-latestTime"
        run_cmd(f"reconstructPar {rec_flag} > log.reconstruct 2>&1", fill_dir)
    else:
        run_cmd("compressibleInterFoam > log.fill 2>&1", fill_dir)
    wall = time.time() - t0
    return wall, t_end


def read_internal_scalar_field(field_path: Path):
    txt = field_path.read_text()
    m = re.search(r"internalField\s+nonuniform\s+List<scalar>\s*\n(\d+)\s*\n\((.*?)\n\)", txt, re.S)
    if m:
        return [float(x) for x in m.group(2).split()]
    m_uni = re.search(r"internalField\s+uniform\s+([0-9.eE+-]+);", txt)
    if m_uni:
        return [float(m_uni.group(1))]
    raise ValueError(f"Could not parse internalField from {field_path}")


def transfer_fill_T_to_cht(fill_dir: Path, cht_dir: Path, T_pour_C: float, T_mold_C: float):
    """Exact 1-to-1 cell transfer of end-of-fill T(x) from Stage 1 to Stage 2."""
    time_dirs = []
    for p in fill_dir.iterdir():
        if p.is_dir():
            try:
                tv = float(p.name)
                if tv > 0:
                    time_dirs.append((tv, p))
            except ValueError:
                pass
    time_dirs.sort()
    t_last, last_dir = time_dirs[-1]

    alpha = read_internal_scalar_field(last_dir / "alpha.metal")
    T_raw = read_internal_scalar_field(last_dir / "T")
    assert len(alpha) == len(T_raw), f"Length mismatch: {len(alpha)} vs {len(T_raw)}"

    filled_T = [t for a, t in zip(alpha, T_raw) if a >= 0.5]
    fill_frac = len(filled_T) / len(alpha)
    mean_T = sum(filled_T) / max(len(filled_T), 1)
    min_T = min(filled_T) if filled_T else (T_pour_C + 273.15)
    max_T = max(filled_T) if filled_T else (T_pour_C + 273.15)

    T_lo = T_mold_C + 273.15
    T_hi = T_pour_C + 273.15 + 5.0
    T_clean = [
        min(max(t if a >= 0.5 else mean_T, T_lo), T_hi)
        for a, t in zip(alpha, T_raw)
    ]

    t_path = cht_dir / "0/metal/T"
    txt = t_path.read_text()
    list_block = "internalField   nonuniform List<scalar>\n" + str(len(T_clean)) + "\n(\n" + "\n".join(f"{v:.4f}" for v in T_clean) + "\n);"
    txt_new = re.sub(r"internalField\s+uniform\s+[^;]+;", list_block, txt, count=1)
    t_path.write_text(txt_new)

    return {
        "t_fill_s": t_last,
        "fill_frac": fill_frac,
        "T_min_fill_C": min_T - 273.15,
        "T_mean_fill_C": mean_T - 273.15,
        "T_max_fill_C": max_T - 273.15,
    }


def parse_step_tcs(cht_dir: Path):
    p = cht_dir / "postProcessing/stepTCs/metal/0/T"
    if not p.exists():
        p = cht_dir / "postProcessing/stepTCs/0/T"
    times, cols = [], [[], [], [], []]
    with p.open() as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 5:
                times.append(float(parts[0]))
                for j in range(4):
                    cols[j].append(float(parts[j + 1]) - 273.15)

    def crossing(T_arr, target):
        for i in range(1, len(times)):
            if T_arr[i - 1] >= target >= T_arr[i]:
                frac = (T_arr[i - 1] - target) / max(T_arr[i - 1] - T_arr[i], 1e-12)
                return times[i - 1] + frac * (times[i] - times[i - 1])
        return float("nan")

    out = []
    for j in range(4):
        T0 = cols[j][0]
        t_Al = crossing(cols[j], 616.0)
        if math.isnan(t_Al) and T0 < 616.0:
            t_Al = 0.0
        t_Sol = crossing(cols[j], 550.7)
        t_SL = t_Sol - t_Al if not (math.isnan(t_Al) or math.isnan(t_Sol)) else float("nan")
        sdas = 10.314 * (t_SL ** 0.326) if t_SL > 0 else float("nan")
        uts = 354.071 - 1.534 * sdas if not math.isnan(sdas) else float("nan")
        out.append({"T0_C": T0, "t_Al_s": t_Al, "t_SL_s": t_SL, "SDAS_um": sdas, "UTS_MPa": uts})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=os.path.expanduser("~/openfoam_casting/phase2_step_test"))
    ap.add_argument("--mode", choices=["lf", "hf", "both"], default="both")
    ap.add_argument("--T-pour", type=float, default=705.0)
    ap.add_argument("--T-mold", type=float, default=280.0)
    ap.add_argument("--v-gate", type=float, default=0.50)
    ap.add_argument("--dx", type=float, default=3.0)
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--end-time", type=float, default=95.0)
    ap.add_argument("--write-interval", type=float, default=2.0)
    ap.add_argument("--fill-frames", type=int, default=6)
    ap.add_argument("--reconstruct-fill-all", action="store_true")
    args = ap.parse_args()

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    modes = ["lf", "hf"] if args.mode == "both" else [args.mode]

    for m in modes:
        print(f"\n================ Running {m.upper()} | T_pour={args.T_pour}C, T_mold={args.T_mold}C, v_gate={args.v_gate} m/s (dx={args.dx}mm) ================")
        cht_dir = work / f"step_{m}_cht"
        t0 = time.time()
        build_cht_case(
            cht_dir,
            T_pour_C=args.T_pour,
            T_mold_C=args.T_mold,
            dx_mm=args.dx,
            end_time=args.end_time,
            write_interval=args.write_interval,
            buoyancy=(m == "hf"),
            n_procs=args.np,
        )

        if m == "hf":
            fill_dir = work / "step_hf_fill"
            fill_wall, _ = build_and_run_vof_fill(
                fill_dir,
                cht_dir / "constant/metal/polyMesh",
                T_pour_C=args.T_pour,
                T_mold_C=args.T_mold,
                v_gate=args.v_gate,
                n_procs=args.np,
                n_frames=args.fill_frames,
                reconstruct_all=args.reconstruct_fill_all,
            )
            fstats = transfer_fill_T_to_cht(fill_dir, cht_dir, args.T_pour, args.T_mold)
            print(
                f"  [Stage 1 VOF Fill] {fill_wall:.1f}s wall | fill={100*fstats['fill_frac']:.1f}% "
                f"| T_fill min/mean/max = {fstats['T_min_fill_C']:.1f} / {fstats['T_mean_fill_C']:.1f} / {fstats['T_max_fill_C']:.1f} C"
            )

        t_s2 = time.time()
        if args.np > 1:
            run_cmd("decomposePar -allRegions -force > log.decompose 2>&1", cht_dir)
            run_cmd(f"mpirun -np {args.np} chtMultiRegionFoam -parallel > log.cht 2>&1", cht_dir)
            run_cmd("reconstructPar -allRegions > log.reconstruct 2>&1", cht_dir)
        else:
            run_cmd("chtMultiRegionFoam > log.cht 2>&1", cht_dir)
        s2_wall = time.time() - t_s2

        # Run custom C++ calcCastingFields (writes 3D ParaView fields + midplane_fields.csv)
        y_cut = args.dx * 1e-3 * 0.99
        c_res = run_cmd(f"calcCastingFields -region metal -yMax {y_cut:.6f}", cht_dir)
        summary_line = [ln for ln in c_res.stdout.splitlines() if "CAST_SUMMARY" in ln]
        total_wall = time.time() - t0

        tcs = parse_step_tcs(cht_dir)
        print(f"  [Stage 2 CHT Solidification] {s2_wall:.1f}s wall (Total: {total_wall:.1f}s)")
        if summary_line:
            print(" ", summary_line[-1].strip())
        print("  Step | Thickness |  T0_s2  |  t_Al   |  t_SL   |  SDAS   | Pred UTS")
        for idx, (thk, r) in enumerate(zip([12, 24, 36, 48], tcs), 1):
            print(
                f"   S{idx}  |   {thk:2d} mm   | {r['T0_C']:6.1f}C | {r['t_Al_s']:6.1f}s | "
                f"{r['t_SL_s']:6.2f}s | {r['SDAS_um']:6.2f}u | {r['UTS_MPa']:6.1f} MPa"
            )


if __name__ == "__main__":
    main()

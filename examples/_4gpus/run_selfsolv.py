#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
from felis.configs import GlobalKeys
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.abfe.main_fe_mbar import calc_mbar
from felis.protocols.abfe.recipes import get_ve_lambdas_with_res, split_replica_exchange_jobs
from felis.utils.omm.omm_tools import get_mbar_results

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
PREPARE = ROOT / "_unset" / "prepare"
EQUIL = ROOT / "_unset" / "equil"
TRJ = ROOT / "_unset" / "trj"
ANALYSIS = ROOT / "_unset" / "analysis"


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def cuda_env(device: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    return env


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def build_lambdas(e_recipe: str, v_recipe: str) -> list[list[float]]:
    lam_e = get_ve_lambdas_with_res(e_recipe, "e", ascend=False, reslam=0.0, suppl_lams=[])
    lam_v = get_ve_lambdas_with_res(v_recipe, "v", ascend=False, reslam=0.0, suppl_lams=[])
    if lam_e[-1] != lam_v[0]:
        raise RuntimeError("Electrostatic and vdW lambda paths do not join")
    return lam_e + lam_v[1:]


def prepare_inputs(eq_snapshots: int) -> None:
    required = [
        INPUT / "solv.gro",
        INPUT / "solv.top",
        INPUT / "solv.itp",
        INPUT / "job.gro",
        INPUT / "job.top",
        INPUT / "job.itp",
        INPUT / "job.sdf",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))

    PREPARE.mkdir(parents=True, exist_ok=True)
    EQUIL.mkdir(parents=True, exist_ok=True)
    TRJ.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)

    natoms = int((INPUT / "job.gro").read_text().splitlines()[1].strip())
    write_json(PREPARE / "ligatoms.json", {"ab": {"ligatoms": list(range(natoms))}})

    gas_gro = INPUT / "job_gas.gro"
    if not gas_gro.is_file():
        run([
            "gmx", "editconf",
            "-f", str(INPUT / "job.gro"),
            "-o", str(gas_gro),
            "-c", "-box", "10", "10", "10",
        ])

    liquid_em_pdb = EQUIL / "liquid_em.pdb"
    liquid_em_gro = EQUIL / "liquid_em.gro"
    if not liquid_em_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:liquid_em",
            f"s:filename.sys:{INPUT / 'solv.top'}",
            f"s:filename.crd:{INPUT / 'solv.gro'}",
            f"s:dir.trj:{EQUIL}",
            "i:integrator.minimize:1",
            "i:integrator.nstep_per_snapshot:500",
            "i:integrator.nsnapshots:20",
        ], env=cuda_env(0))

    if not liquid_em_gro.is_file():
        run([
            "gmx", "editconf",
            "-f", str(liquid_em_pdb),
            "-o", str(liquid_em_gro),
        ])

    liquid_eq_pdb = EQUIL / "liquid_eq.pdb"
    liquid_eq_gro = EQUIL / "liquid_eq.gro"
    if not liquid_eq_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:liquid_eq",
            f"s:filename.sys:{INPUT / 'solv.top'}",
            f"s:filename.crd:{liquid_em_gro}",
            f"s:dir.trj:{EQUIL}",
            "i:integrator.npt:1",
            "i:integrator.nstep_per_snapshot:2500",
            f"i:integrator.nsnapshots:{eq_snapshots}",
            "f:integrator.targetT_K:298.15",
            "f:integrator.targetP_bar:1.01325",
        ], env=cuda_env(0))

    if not liquid_eq_gro.is_file():
        run([
            "gmx", "editconf",
            "-f", str(liquid_eq_pdb),
            "-o", str(liquid_eq_gro),
        ])

    gas_em_pdb = EQUIL / "gas_em.pdb"
    gas_em_gro = EQUIL / "gas_em.gro"
    if not gas_em_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:gas_em",
            f"s:filename.sys:{INPUT / 'job.top'}",
            f"s:filename.crd:{gas_gro}",
            f"s:dir.trj:{EQUIL}",
            "i:integrator.minimize:1",
            "i:integrator.nstep_per_snapshot:500",
            "i:integrator.nsnapshots:20",
        ], env=cuda_env(1))

    if not gas_em_gro.is_file():
        run([
            "gmx", "editconf",
            "-f", str(gas_em_pdb),
            "-o", str(gas_em_gro),
        ])



def leg_outputs_complete(
    leg_trj: Path,
    leg: str,
    ngroups: int,
    snapshots: int,
    nranks: int,
) -> bool:
    """Check whether every replica-exchange group completed all iterations."""
    marker = f"Iteration {snapshots}/{snapshots}"

    for gpu_id in range(ngroups):
        nc = leg_trj / f"{leg}{gpu_id}.nc"
        if not nc.is_file() or nc.stat().st_size == 0:
            return False

        logs = sorted(
            leg_trj.glob(f"{leg}{gpu_id}.rank*.rexlog")
        )
        if len(logs) < nranks:
            return False

        for log in logs:
            content = log.read_text(errors="replace")
            if marker not in content:
                return False

    return True

def launch_leg(
    *,
    leg: str,
    top: Path,
    crd: Path,
    npt: int,
    lambdas: list[list[float]],
    snapshots: int,
    steps_per_snapshot: int,
    np_per_gpu: int,
    ngpus: int,
    checkpoint_interval: int,
) -> list[Path]:
    leg_trj = TRJ / leg
    leg_trj.mkdir(parents=True, exist_ok=True)

    lambda_cfg = PREPARE / f"{leg}_lambda.json"
    write_json(lambda_cfg, {"ab": {"lam_list": lambdas}})

    groups = split_replica_exchange_jobs(ngpus, list(range(len(lambdas))))

    existing_nc = sorted(
        (
            p for p in leg_trj.glob(f"{leg}*.nc")
            if p.stem[len(leg):].isdigit()
        ),
        key=lambda p: int(p.stem[len(leg):]),
    )

    if leg_outputs_complete(
        leg_trj,
        leg,
        len(groups),
        snapshots,
        np_per_gpu,
    ):
        print(
            f"{leg} leg already completed; "
            f"reusing {len(existing_nc)} NetCDF files",
            flush=True,
        )
        return existing_nc

    processes: list[tuple[int, subprocess.Popen]] = []

    for gpu_id, indices in enumerate(groups):
        stem = f"{leg}{gpu_id}"
        common_cmd = [
            sys.executable,
            "-m", "felis.app.dyn.repex",
            "--cfg", str(lambda_cfg), str(PREPARE / "ligatoms.json"),
            "--tkv",
            f"s:filename.stem:{stem}",
            f"s:filename.monomer:{INPUT / 'job.sdf'}",
            f"s:filename.sys:{top}",
            f"s:filename.crd:{crd}",
            f"s:dir.trj:{leg_trj}",
            f"i:openmm.checkpoint_interval:{checkpoint_interval}",
            f"i:integrator.npt:{npt}",
            f"i:integrator.nstep_per_snapshot:{steps_per_snapshot}",
            f"i:integrator.nsnapshots:{snapshots}",
            "f:integrator.targetT_K:298.15",
            "f:integrator.targetP_bar:1.01325",
            "--rextkv",
        ]
        common_cmd.extend(f"i:ab.ilam:{idx}" for idx in indices)
        cmd = JobContext.build_cuda_mps_mpirun_command(common_cmd, gpu_id=gpu_id, np=np_per_gpu)
        print(f"Launching {leg} group {gpu_id}: states {indices}", flush=True)
        processes.append((gpu_id, subprocess.Popen(cmd, cwd=ROOT, env=os.environ.copy())))

    failures = []
    for gpu_id, proc in processes:
        code = proc.wait()
        if code != 0:
            failures.append((gpu_id, code))
    if failures:
        if leg_outputs_complete(
            leg_trj,
            leg,
            len(groups),
            snapshots,
            np_per_gpu,
        ):
            print(
                f"WARNING: {leg} launcher returned {failures}, "
                "but every replica-exchange group completed; continuing.",
                flush=True,
            )
        else:
            raise RuntimeError(
                f"{leg} replica-exchange failures: {failures}"
            )

    return sorted(
        (
            p for p in leg_trj.glob(f"{leg}*.nc")
            if p.stem[len(leg):].isdigit()
        ),
        key=lambda p: int(p.stem[len(leg):]),
    )


def analyze_leg(leg: str, nc_files: list[Path], checkpoint_interval: int) -> tuple[float, float]:
    if not nc_files:
        raise RuntimeError(f"No NetCDF files found for {leg}")

    outdir = ANALYSIS / leg
    outdir.mkdir(parents=True, exist_ok=True)
    df = calc_mbar(
        stem=leg.upper(),
        nc_list=[str(p) for p in nc_files],
        checkpoint_interval=checkpoint_interval,
        outdir=str(outdir),
    )
    total_from_table = pd.to_numeric(df["MBAR"]).sum()

    dg_total = 0.0
    var_total = 0.0
    for nc in nc_files:
        gk = GlobalKeys()
        gk.openmm.checkpoint_interval = checkpoint_interval
        result = get_mbar_results(str(nc), gk)
        kt_kcal = result["kT_kJ_mol"] / 4.184
        dg_total += float(result["fe"][0, -1] * kt_kcal)
        sigma = float(result["std_fe"][0, -1] * kt_kcal)
        var_total += sigma * sigma

    if not math.isclose(dg_total, float(total_from_table), rel_tol=1e-6, abs_tol=1e-4):
        print(
            f"WARNING: MBAR table rounding difference for {leg}: "
            f"{dg_total} vs {total_from_table}; using full-precision value.",
            flush=True,
        )
    return dg_total, math.sqrt(var_total)


def main() -> None:
    global PREPARE, EQUIL, TRJ, ANALYSIS

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "production"], default="smoke")
    args = parser.parse_args()

    work = ROOT / args.mode
    PREPARE = work / "prepare"
    EQUIL = work / "equil"
    TRJ = work / "trj"
    ANALYSIS = work / "analysis"

    if args.mode == "smoke":
        e_recipe, v_recipe = "e05", "v05"
        eq_snapshots = 200       # 1 ns at 2500 steps/snapshot and 2 fs/step
        fe_snapshots = 200       # 1 ns per lambda state
    else:
        e_recipe, v_recipe = "e11", "v18"
        eq_snapshots = 4000      # 20 ns; existing equilibration will be reused
        fe_snapshots = 100       # 0.5 ns per lambda state

    steps_per_snapshot = 2500
    checkpoint_interval = 50
    ngpus = 4
    np_per_gpu = 4

    prepare_inputs(eq_snapshots)
    lambdas = build_lambdas(e_recipe, v_recipe)

    liquid_nc = launch_leg(
        leg="liquid",
        top=INPUT / "solv.top",
        crd=EQUIL / "liquid_eq.gro",
        npt=1,
        lambdas=lambdas,
        snapshots=fe_snapshots,
        steps_per_snapshot=steps_per_snapshot,
        np_per_gpu=np_per_gpu,
        ngpus=ngpus,
        checkpoint_interval=checkpoint_interval,
    )

    gas_nc = launch_leg(
        leg="gas",
        top=INPUT / "job.top",
        crd=EQUIL / "gas_em.gro",
        npt=0,
        lambdas=lambdas,
        snapshots=fe_snapshots,
        steps_per_snapshot=steps_per_snapshot,
        np_per_gpu=np_per_gpu,
        ngpus=ngpus,
        checkpoint_interval=checkpoint_interval,
    )

    dg_liq, sig_liq = analyze_leg("liquid", liquid_nc, checkpoint_interval)
    dg_gas, sig_gas = analyze_leg("gas", gas_nc, checkpoint_interval)
    dg_self = dg_gas - dg_liq
    sig_self = math.sqrt(sig_gas**2 + sig_liq**2)

    result = pd.DataFrame([{
        "mode": args.mode,
        "dG_ann_liquid_kcal_mol": dg_liq,
        "sigma_liquid_kcal_mol": sig_liq,
        "dG_ann_gas_kcal_mol": dg_gas,
        "sigma_gas_kcal_mol": sig_gas,
        "dG_self_solv_kcal_mol": dg_self,
        "sigma_self_solv_kcal_mol": sig_self,
    }])
    result.to_csv(ANALYSIS / "selfsolv.tsv", sep="\t", index=False, float_format="%.6f")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

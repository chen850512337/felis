#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
from felis.configs import GlobalKeys
from felis.protocols.abfe.job_context import JobContext
from felis.protocols.abfe.main_fe_mbar import calc_mbar
from felis.protocols.abfe.recipes import get_ve_lambdas_with_res, split_replica_exchange_jobs
from felis.utils.omm.omm_tools import get_mbar_results


def run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env, check=True)


def cuda_env(device: int) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(device)
    return env


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def build_lambdas(e_recipe: str, v_recipe: str) -> list[list[float]]:
    # electrostatic
    lam_e = get_ve_lambdas_with_res(
        e_recipe, "e", ascend=False, reslam=0.0, suppl_lams=[]
    )
    # vdW
    lam_v = get_ve_lambdas_with_res(
        v_recipe, "v", ascend=False, reslam=0.0, suppl_lams=[]
    )
    if lam_e[-1] != lam_v[0]:
        raise RuntimeError("Electrostatic and vdW lambda paths do not join")
    return lam_e + lam_v[1:]


def prepare_inputs(
    input_dir: Path,
    prepare_dir: Path,
    equil_dir: Path,
    eq_snapshots: int,
) -> None:
    required = [
        input_dir / "solv.gro",
        input_dir / "solv.top",
        input_dir / "solv.itp",
        input_dir / "job.gro",
        input_dir / "job.top",
        input_dir / "job.itp",
        input_dir / "job.sdf",
    ]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing input files:\n" + "\n".join(missing))

    prepare_dir.mkdir(parents=True, exist_ok=True)
    equil_dir.mkdir(parents=True, exist_ok=True)

    natoms = int((input_dir / "job.gro").read_text().splitlines()[1].strip())
    write_json(prepare_dir / "ligatoms.json", {"ab": {"ligatoms": list(range(natoms))}})

    gas_gro = input_dir / "job_gas.gro"
    if not gas_gro.is_file():
        run([
            "gmx", "editconf",
            "-f", str(input_dir / "job.gro"),
            "-o", str(gas_gro),
            "-c", "-box", "10", "10", "10",
        ])

    liquid_em_pdb = equil_dir / "liquid_em.pdb"
    liquid_em_gro = equil_dir / "liquid_em.gro"
    
    if not liquid_em_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:liquid_em",
            f"s:filename.sys:{input_dir / 'solv.top'}",
            f"s:filename.crd:{input_dir / 'solv.gro'}",
            f"s:dir.trj:{equil_dir}",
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

    liquid_eq_pdb = equil_dir / "liquid_eq.pdb"
    liquid_eq_gro = equil_dir / "liquid_eq.gro"
    
    if not liquid_eq_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:liquid_eq",
            f"s:filename.sys:{input_dir / 'solv.top'}",
            f"s:filename.crd:{liquid_em_gro}",
            f"s:dir.trj:{equil_dir}",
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

    gas_em_pdb = equil_dir / "gas_em.pdb"
    gas_em_gro = equil_dir / "gas_em.gro"
    if not gas_em_pdb.is_file():
        run([
            sys.executable, "-m", "felis.app.dyn.vanilla",
            "--tkv",
            "s:filename.stem:gas_em",
            f"s:filename.sys:{input_dir / 'job.top'}",
            f"s:filename.crd:{gas_gro}",
            f"s:dir.trj:{equil_dir}",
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
    input_dir: Path,
    prepare_dir: Path,
    trj_dir: Path,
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
    leg_trj = trj_dir / leg
    leg_trj.mkdir(parents=True, exist_ok=True)

    lambda_cfg = prepare_dir / f"{leg}_lambda.json"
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
            "--cfg", str(lambda_cfg), str(prepare_dir / "ligatoms.json"),
            "--tkv",
            f"s:filename.stem:{stem}",
            f"s:filename.monomer:{input_dir / 'job.sdf'}",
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
        processes.append((gpu_id, subprocess.Popen(cmd, env=os.environ.copy())))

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


def analyze_leg(
    leg: str,
    nc_files: list[Path],
    checkpoint_interval: int,
    analysis_dir: Path,
) -> tuple[float, float]:
    if not nc_files:
        raise RuntimeError(f"No NetCDF files found for {leg}")

    outdir = analysis_dir / leg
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path, required=True,
        help="Directory containing solv.* and job.* inputs.",
    )
    parser.add_argument(
        "--prepare-dir", type=Path, required=True,
        help="Preparation-output directory."
    )
    parser.add_argument(
        "--equil-dir", type=Path, required=True,
        help="Equilibration-output directory."
    )
    parser.add_argument(
        "--trj-dir", type=Path, required=True,
        help="Replica-exchange trajectory directory."
    )
    parser.add_argument(
        "--analysis-dir", type=Path, required=True,
        help="MBAR analysis-output directory."
    )
    parser.add_argument(
        "--mode", choices=["smoke", "production"], default="production"
    )
    args = parser.parse_args()

    
    input_dir = args.input_dir.resolve()
    prepare_dir = args.prepare_dir.resolve()
    equil_dir = args.equil_dir.resolve()
    trj_dir = args.trj_dir.resolve()
    analysis_dir = args.analysis_dir.resolve()

    if args.mode == "smoke":
        e_recipe, v_recipe = "e05", "v05"
        eq_snapshots = 200       # 1 ns at 2500 steps/snapshot and 2 fs/step
        fe_snapshots = 200       # 1 ns per lambda state
    elif args.mode == "production":
        e_recipe, v_recipe = "e11", "v18"
        eq_snapshots = 4000      # 20 ns; existing equilibration will be reused
        fe_snapshots = 100       # 0.5 ns per lambda state

    steps_per_snapshot = 2500
    checkpoint_interval = 50
    ngpus = 4
    np_per_gpu = 4

    prepare_inputs(
        input_dir=input_dir,
        prepare_dir=prepare_dir,
        equil_dir=equil_dir,
        eq_snapshots=eq_snapshots,
    )
    lambdas = build_lambdas(e_recipe, v_recipe)

    liquid_nc = launch_leg(
        input_dir=input_dir,
        prepare_dir=prepare_dir,
        trj_dir=trj_dir,
        leg="liquid",
        top=input_dir / "solv.top",
        crd=equil_dir / "liquid_eq.gro",
        npt=1,
        lambdas=lambdas,
        snapshots=fe_snapshots,
        steps_per_snapshot=steps_per_snapshot,
        np_per_gpu=np_per_gpu,
        ngpus=ngpus,
        checkpoint_interval=checkpoint_interval,
    )

    gas_nc = launch_leg(
        input_dir=input_dir,
        prepare_dir=prepare_dir,
        trj_dir=trj_dir,
        leg="gas",
        top=input_dir / "job.top",
        crd=equil_dir / "gas_em.gro",
        npt=0,
        lambdas=lambdas,
        snapshots=fe_snapshots,
        steps_per_snapshot=steps_per_snapshot,
        np_per_gpu=np_per_gpu,
        ngpus=ngpus,
        checkpoint_interval=checkpoint_interval,
    )

    dg_liq, sig_liq = analyze_leg(
        "liquid", liquid_nc, checkpoint_interval, analysis_dir
    )
    dg_gas, sig_gas = analyze_leg(
        "gas", gas_nc, checkpoint_interval, analysis_dir
    )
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
    result.to_csv(analysis_dir / "selfsolv.tsv", sep="\t", index=False, float_format="%.6f")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

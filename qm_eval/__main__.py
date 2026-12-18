"""Run from the unpacked project root with python -B -m qm_eval."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from . import demo
from .packets import prepare
from .runtime import VERSIONS, ARMS, predict


def save(path, arrays):
    if path.suffix.lower() != ".npz":
        raise ValueError("--output must end in .npz")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)


def main():
    parser = argparse.ArgumentParser(description="QinMeng offline inference. Output files must be new.")
    commands = parser.add_subparsers(dest="cmd", required=True)
    commands.add_parser("check", help="Exercise all configurations on synthetic inputs using CPU")
    example = commands.add_parser("template", help="Generate a synthetic input packet")
    example.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("evaluate", help="Infer actions and probabilities. Does not score NAVHARD.")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--version", choices=VERSIONS, default="speed")
    run.add_argument("--arm", choices=ARMS, default="C8_memory")
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--bf16", action="store_true", help="Use CUDA BF16 autocast for the readout only")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.cmd == "check":
        report = demo.check()
    elif args.cmd == "template":
        save(args.output, demo.synthetic())
        report = dict(synthetic=True, output=str(args.output))
    else:
        if args.bf16 and args.device != "cuda":
            parser.error("--bf16 requires --device cuda")
        with np.load(args.input, allow_pickle=False) as z:
            packet = {k: z[k] for k in z.files}
        batch = prepare(packet, args.version)
        result = predict(batch, args.version, args.arm, args.device, bf16=args.bf16)
        complete, ref = batch["complete"], batch["anchor"]
        chosen = result["action"]
        save(args.output, dict(**result, complete=complete, anchor=ref,
            selected_paths=batch["paths"][np.arange(len(ref)), chosen]))
        report = dict(version=args.version, arm=args.arm, device=args.device, bf16=args.bf16,
                      windows=len(ref), complete=int(complete.sum()), fallback=int((~complete).sum()),
                      changed_vs_cf=int((ref != chosen).sum()), action_preview=chosen[:10].tolist(),
                      output=str(args.output), hard_score=None)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

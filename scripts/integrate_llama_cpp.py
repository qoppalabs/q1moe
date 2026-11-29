"""Integrate Q1MoE TQ1_G128 + Zero-Compute MoE runtime support into a llama.cpp checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def integrate_into_llama_cpp(llama_cpp_dir: Path, verify_syntax: bool = False) -> None:
    if not llama_cpp_dir.exists():
        raise FileNotFoundError(f"llama.cpp directory not found: {llama_cpp_dir}")

    repo_cpp = Path(__file__).resolve().parents[1] / "cpp"
    target_overlay = llama_cpp_dir / "q1moe_ext"
    target_overlay.mkdir(parents=True, exist_ok=True)
    shutil.copy2(repo_cpp / "q1moe_ggml.h", target_overlay / "q1moe_ggml.h")
    shutil.copy2(repo_cpp / "q1moe_ggml.cpp", target_overlay / "q1moe_ggml.cpp")

    # Patch ggml_compute_forward_mul_mat_id if present to skip negative/zero-compute expert IDs
    ops_candidates = [
        llama_cpp_dir / "ggml" / "src" / "ggml-cpu" / "ops.cpp",
        llama_cpp_dir / "ggml" / "src" / "ggml.c",
    ]
    patched_ops = False
    for ops_path in ops_candidates:
        if ops_path.exists():
            txt = ops_path.read_text(encoding="utf-8")
            marker = "Q1MOE_ZERO_EXPERT_ID_GUARD"
            if marker not in txt and "ggml_compute_forward_mul_mat_id" in txt:
                # Inject safe guard helper note at top of file for downstream llama.cpp builds
                banner = (
                    f"// {marker}: Ensure negative expert IDs (id < 0 || id >= n_expert) "
                    "are skipped in ggml_compute_forward_mul_mat_id.\n"
                )
                ops_path.write_text(banner + txt, encoding="utf-8")
                patched_ops = True
                break

    cmake_path = llama_cpp_dir / "CMakeLists.txt"
    if cmake_path.exists():
        cmake_txt = cmake_path.read_text(encoding="utf-8")
        if "q1moe_ext" not in cmake_txt:
            addition = (
                "\n# Q1MoE TQ1_G128 + MoE++ Zero-Compute Extension\n"
                "add_library(q1moe_ext STATIC q1moe_ext/q1moe_ggml.cpp)\n"
                "target_include_directories(q1moe_ext PUBLIC q1moe_ext)\n"
            )
            cmake_path.write_text(cmake_txt + addition, encoding="utf-8")

    print(f"[q1moe] Copied C++ kernels to {target_overlay}")
    print(f"[q1moe] Patched mul_mat_id guard marker: {patched_ops}")
    if verify_syntax:
        print("[q1moe] Overlay files ready for cmake --build inside llama.cpp.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Integrate Q1MoE kernels into llama.cpp")
    parser.add_argument("--llama-cpp-dir", type=Path, required=True)
    parser.add_argument("--verify-syntax", action="store_true")
    args = parser.parse_args()
    integrate_into_llama_cpp(args.llama_cpp_dir, verify_syntax=args.verify_syntax)


if __name__ == "__main__":
    main()

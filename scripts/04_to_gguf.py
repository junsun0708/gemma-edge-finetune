"""
04_to_gguf.py
=============
HF 형식의 merged 모델 -> GGUF (F16) -> Q4_K_M / Q5_K_M / Q8_0 양자화.

전제: llama.cpp 가 클론되어 있어야 함 (LLAMA_CPP 환경변수 또는 --llama-cpp 인자).
    git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp
    cd ~/llama.cpp && make -j   # quantize 바이너리 빌드

사용법:
    LLAMA_CPP=~/llama.cpp python scripts/04_to_gguf.py \\
        --src models/gemma-edge-merged \\
        --out models/gguf \\
        --quants Q4_K_M Q5_K_M Q8_0
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd: list[str]) -> None:
    print(f"[run] {' '.join(cmd)}")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        sys.exit(res.returncode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("models/gemma-edge-merged"))
    ap.add_argument("--out", type=Path, default=Path("models/gguf"))
    ap.add_argument("--quants", nargs="+",
                    default=["Q4_K_M", "Q5_K_M", "Q8_0"],
                    help="llama.cpp quantize 타입 목록")
    ap.add_argument("--llama-cpp", type=Path, default=None,
                    help="llama.cpp 디렉토리. 미지정 시 $LLAMA_CPP 환경변수 사용")
    ap.add_argument("--name", default="gemma-edge",
                    help="출력 파일 베이스 이름")
    args = ap.parse_args()

    llama_cpp = args.llama_cpp or Path(os.environ.get("LLAMA_CPP", "")).expanduser()
    if not llama_cpp or not llama_cpp.exists():
        sys.exit(
            "[error] llama.cpp 경로를 찾을 수 없습니다. "
            "git clone https://github.com/ggerganov/llama.cpp 후 "
            "LLAMA_CPP=<경로> 로 지정하세요."
        )

    convert_script = llama_cpp / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        sys.exit(f"[error] {convert_script} 없음. llama.cpp 최신 버전을 받으세요.")

    quantize_bin = None
    for candidate in (
        llama_cpp / "llama-quantize",
        llama_cpp / "build" / "bin" / "llama-quantize",
        llama_cpp / "quantize",
    ):
        if candidate.exists():
            quantize_bin = candidate
            break
    if quantize_bin is None:
        sys.exit(
            "[error] llama-quantize 바이너리 없음. "
            "llama.cpp 디렉토리에서 `cmake -B build && cmake --build build -j` 실행 후 재시도."
        )

    args.out.mkdir(parents=True, exist_ok=True)
    f16_path = args.out / f"{args.name}-f16.gguf"

    # 1) HF -> GGUF F16
    run([
        sys.executable, str(convert_script),
        str(args.src),
        "--outfile", str(f16_path),
        "--outtype", "f16",
    ])

    # 2) F16 -> Q*
    sizes: dict[str, int] = {"F16": f16_path.stat().st_size}
    for q in args.quants:
        qpath = args.out / f"{args.name}-{q}.gguf"
        run([str(quantize_bin), str(f16_path), str(qpath), q])
        sizes[q] = qpath.stat().st_size

    print("\n[gguf] 크기 비교")
    print(f"{'type':<10} {'MB':>10}")
    for k, v in sizes.items():
        print(f"{k:<10} {v / 1024 / 1024:>10.1f}")

    # F16 은 너무 크면 삭제 (옵션)
    if os.environ.get("KEEP_F16") != "1":
        f16_path.unlink(missing_ok=True)
        print(f"[gguf] F16 삭제 (KEEP_F16=1 로 보존 가능)")

    _ = shutil  # mark used


if __name__ == "__main__":
    main()

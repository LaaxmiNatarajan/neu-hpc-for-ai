import modal

app = modal.App("qwen3-moe-cutile-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "numpy",
        "cuda-tile[tileiras]",
    )
)


@app.function(image=image, gpu="H200", timeout=1800)
def test_cutile():
    import torch
    import cuda.tile as ct

    @ct.kernel
    def tiled_gemm(
        A,
        B,
        C,
        M: ct.Constant[int],
        N: ct.Constant[int],
        K: ct.Constant[int],
        TM: ct.Constant[int],
        TN: ct.Constant[int],
        TK: ct.Constant[int],
    ):
        pid_m = ct.bid(0)
        pid_n = ct.bid(1)

        acc = ct.full((TM, TN), 0.0, dtype=ct.float32)

        for k in range(ct.cdiv(K, TK)):
            a = ct.load(
                A,
                index=(pid_m, k),
                shape=(TM, TK),
                padding_mode=ct.PaddingMode.ZERO,
            )
            b = ct.load(
                B,
                index=(k, pid_n),
                shape=(TK, TN),
                padding_mode=ct.PaddingMode.ZERO,
            )
            acc = ct.mma(a, b, acc)

        ct.store(C, index=(pid_m, pid_n), tile=acc)

    print("=" * 60)
    print("QWEN3 MOE CUDA TILE GEMM TEST")
    print("=" * 60)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))

    # Non-square dimensions also test edge-tile handling.
    M, K, N = 128, 256, 96
    TM, TN, TK = 32, 32, 32

    A = torch.randn(M, K, device="cuda", dtype=torch.float16)
    B = torch.randn(K, N, device="cuda", dtype=torch.float16)
    C = torch.empty(M, N, device="cuda", dtype=torch.float32)

    grid = (
        (M + TM - 1) // TM,
        (N + TN - 1) // TN,
    )

    tiled_gemm[(1,)] if False else None  # No-op; launch below uses ct.launch.

    ct.launch(
        torch.cuda.current_stream(),
        grid,
        tiled_gemm,
        (A, B, C, M, N, K, TM, TN, TK),
    )

    torch.cuda.synchronize()

    expected = A.float() @ B.float()
    max_error = (C - expected).abs().max().item()
    mean_error = (C - expected).abs().mean().item()

    print("Input A:", tuple(A.shape))
    print("Input B:", tuple(B.shape))
    print("Output:", tuple(C.shape))
    print("Maximum absolute error:", max_error)
    print("Mean absolute error:", mean_error)

    torch.testing.assert_close(C, expected, rtol=2e-2, atol=2e-2)

    print("[PASS] CUDA Tile GEMM correctness test")


@app.local_entrypoint()
def main():
    test_cutile.remote()

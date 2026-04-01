"""Pre-compute Lloyd-Max codebooks for common configurations."""

from turboquant.codebook import CodebookManager


def main():
    manager = CodebookManager()
    dims = [64, 128]
    bits = [1, 2, 3, 4]
    print(f"Pre-computing codebooks for dims={dims}, bits={bits}...")
    manager.precompute(dims, bits)
    print("Done! Codebooks saved to codebooks/")


if __name__ == "__main__":
    main()

"""Build the four Windows snapshots in a new directory, without switching branches."""
import argparse
from pathlib import Path
import shutil
import subprocess as sp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LIVE7 = "0cb92fe32da1a6fa2dd94078e640494565bd08bb"
ANCHOR = "5c575ff7b9767ab70556e8d7820f12fa001f9933"
SPLIT = "0b7bc7ce0f53044a8708fe08a605a592d65b0b66"


def run(cwd, *args, **kw):
    sp.run(args, cwd=cwd, check=True, **kw)


def snapshot(root, name, commit):
    tree = root / name
    tree.mkdir()
    archive = tree / "native.tar"
    run(REPO, "git", "-c", "core.autocrlf=false", "archive", "-o", archive, commit, "native")
    run(tree, "tar", "-xf", archive)
    return tree


def compile_tree(tree, jobs, *targets):
    run(tree, "cmake", "-G", "Ninja", "-S", "native", "-B", "build",
        "-DCMAKE_BUILD_TYPE=Release", "-DH3_TESTS=OFF", "-DCMAKE_CUDA_ARCHITECTURES=89")
    run(tree, "cmake", "--build", "build", "--target", *targets, "-j", str(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory outside the checkout")
    parser.add_argument("-j", type=int, default=10)
    args = parser.parse_args()
    root = args.destination.resolve()
    if root.is_relative_to(REPO) or args.j < 1:
        parser.error("choose a new external directory and a positive job count")
    root.mkdir(parents=True)
    out = root / "bin"
    out.mkdir()

    legacy = snapshot(root, "live-1214", LIVE7)
    patch = (HERE / "live-latent-7-tela.patch").read_bytes().replace(b"\r\n", b"\n")
    run(legacy, "git", "apply", "--reverse", "--directory=native", "-", input=patch)
    compile_tree(legacy, args.j, "h3-cli", "h3")
    for name in ("tela.exe", "h3.dll"):
        shutil.copyfile(legacy / "build" / name, out / name)

    live = snapshot(root, "live-7", LIVE7)
    compile_tree(live, args.j, "h3-cli")
    shutil.copyfile(live / "build/tela.exe", out / "tela-live7.exe")

    anchor = snapshot(root, "live-7-anchor", ANCHOR)
    compile_tree(anchor, args.j, "h3-cli")
    shutil.copyfile(anchor / "build/tela.exe", out / "tela-live7-anchor.exe")

    # The split commit changes only pipeline.cpp. Reuse the local CUDA objects.
    delta = sp.check_output(["git", "diff", "--no-ext-diff", ANCHOR, SPLIT, "--", "native"], cwd=REPO)
    run(anchor, "git", "apply", "-", input=delta)
    compile_tree(anchor, args.j, "h3-cli")
    shutil.copyfile(anchor / "build/tela.exe", out / "tela-live7-split.exe")


if __name__ == "__main__":
    main()

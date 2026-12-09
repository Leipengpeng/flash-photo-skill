from pathlib import Path
import argparse
import python_minifier


def compact(text, dest, public=(), global_names=False):
    code = python_minifier.minify(text, filename=dest.name,
        remove_literal_statements=True, rename_globals=global_names,
        preserve_globals=list(public), preserve_shebang=False,
        remove_annotations=False, convert_posargs_to_args=False)
    compile(code, str(dest), "exec")
    dest.write_text(code + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--rename-globals", action="store_true")
    cli.add_argument("--keep", action="append", default=[])
    args = cli.parse_args()
    if args.source.resolve() == args.output.resolve():
        cli.error("Choose a separate output file.")
    compact(args.source.read_text(encoding="utf8"), args.output, args.keep, args.rename_globals)

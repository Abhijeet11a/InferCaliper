"""Read a local journal and optionally save an offline HTML report."""

from argparse import ArgumentParser
from pathlib import Path

from infercaliper import Client


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--id", help="Experiment ID to export")
    parser.add_argument("--output", type=Path, help="New .html file")
    args = parser.parse_args()
    if (args.id is None) != (args.output is None):
        parser.error("Specify both --id and --output, or neither.")

    client = Client(args.database)
    if args.id is None:
        runs = client.list_runs()
        if not runs:
            print("No experiments found. Check the journal path or run a benchmark.")
        for row in runs:
            print(row["created"], row["id"], row["status"])
        return

    html = client.export(args.id, "html")
    with args.output.open("x", encoding="utf-8", newline="") as destination:
        destination.write(html)
    print(args.output)


if __name__ == "__main__":
    main()

"""Command line entry points."""

import argparse


def run(argv: list[str] | None = None) -> None:
    """Parse the command line and run ``train`` or ``serve``.

    Args:
        argv (list[str] | None): Arguments, ``sys.argv`` when None.
    """
    parser = argparse.ArgumentParser(prog="salary_prediction")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="clean data, train, track in MLflow and register the winner")
    train.add_argument("--catalog", default=None, help="path to the dataset catalog")

    serve = commands.add_parser("serve", help="start the prediction API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)

    from salary_prediction.commons.utils import setup_logging

    setup_logging()
    if args.command == "train":
        from salary_prediction.jobs.pipeline import run_training

        summary = run_training(args.catalog)
        print(summary["report"])
    else:
        import uvicorn

        from salary_prediction.serving.app import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)

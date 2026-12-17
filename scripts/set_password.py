"""Usage: python scripts/set_password.py <username> --role admin|pd_engineer|user."""

import argparse
import getpass
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from doppel import config
from doppel.auth import ROLES, set_password


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--role", choices=ROLES, required=True)
    args = parser.parse_args()
    warnings.simplefilter("error", getpass.GetPassWarning)
    password = getpass.getpass("Password: ")
    if not password or password != getpass.getpass("Confirm password: "):
        parser.error("Passwords must be nonempty and identical")
    set_password(config.DATA_DIR / "users.json", args.username, args.role, password)
    print("Account saved.")


if __name__ == "__main__":
    main()

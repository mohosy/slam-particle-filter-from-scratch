"""V&V test suite entry point."""

from vv.runner import run_all, print_report


def main():
    print("=" * 60)
    print("  Particle Filter SLAM — V&V Test Suite")
    print("=" * 60)
    print()
    results = run_all()
    print_report(results)


if __name__ == "__main__":
    main()

"""SASR Mod Tool launcher.  No arguments -> GUI.  With a command (see README) -> command line."""
import sys

def main():
    # any command word -> command line (a list here went stale: newer commands such as ssrt-to-json opened the GUI); no argument or a file path -> GUI
    import os
    if len(sys.argv) > 1 and not os.path.exists(sys.argv[1]):
        from sasr.cli import main as cli_main
        sys.exit(cli_main())
    from sasr.gui import main as gui_main
    gui_main()


if __name__ == "__main__":
    main()

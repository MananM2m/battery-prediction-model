import sys
from battery_prediction.cli import main
if __name__ == '__main__':
    main(['evaluate', *sys.argv[1:]])

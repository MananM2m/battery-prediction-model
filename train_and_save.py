import sys
from battery_prediction.cli import main
if __name__ == '__main__':
    main(['train', *sys.argv[1:]])

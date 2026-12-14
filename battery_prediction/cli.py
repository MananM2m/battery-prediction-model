import argparse
from battery_prediction.data.generator import generate
from battery_prediction.models.training import train,evaluate

def main(argv=None):
    parser=argparse.ArgumentParser(description='Battery telemetry prediction')
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('generate'); p.add_argument('--out',default='data/telemetry.csv'); p.add_argument('--n',type=int,default=2000); p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('train'); p.add_argument('--data',default='data/telemetry.csv'); p.add_argument('--out',default='models'); p.add_argument('--seed',type=int,default=42)
    p=sub.add_parser('evaluate'); p.add_argument('--data',default='data/telemetry.csv'); p.add_argument('--models',default='models'); p.add_argument('--out',default='results/metrics/metrics.csv')
    p=sub.add_parser('serve'); p.add_argument('--models',default='models'); p.add_argument('--host',default='127.0.0.1'); p.add_argument('--port',type=int,default=8000)
    args=parser.parse_args(argv)
    if args.command=='generate':
        df=generate(args.n,args.out,args.seed); print(f'Generated {len(df)} rows: {args.out}')
    elif args.command=='train':
        meta=train(args.data,args.out,args.seed); print({k:v['best'] for k,v in meta['targets'].items()})
    elif args.command=='evaluate':
        print(evaluate(args.data,args.models,args.out).to_string(index=False))
    else:
        import uvicorn
        from battery_prediction.api.app import create_app
        uvicorn.run(create_app(args.models),host=args.host,port=args.port)

if __name__=='__main__':
    main()

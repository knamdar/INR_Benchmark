import json
import sys
params = json.load(open(sys.argv[1]))
args = ""
for k, v in params.items():
    args += f"--{k.replace('_', '-')} {v} "
print(args.strip())

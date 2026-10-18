"""Build an allowlisted source archive; never packages private inputs or run outputs."""
import argparse
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]


def package(output):
    sources=[]
    for name in ['README.md','LICENSE','requirements.txt','requirements-dev.txt','.gitignore']:
        sources.append(ROOT/name)
    sources.extend(ROOT/'configs'/name for name in ['ollama.yaml','vllm.yaml','portable-ollama.yaml'])
    for directory,suffixes in [('dgx_signbank',{'.py'}),('prompts',{'.md'}),('scripts',{'.py','.sh'}),('tests',{'.py'}),('docs',{'.md'})]:
        sources.extend(p for p in (ROOT/directory).rglob('*') if p.is_file() and p.suffix in suffixes)
    sources.append(ROOT/'dgx_signbank/legacy/SOURCES.json')
    with tarfile.open(output,'w:gz') as archive:
        for path in sorted(set(sources)):
            archive.add(path,arcname=str(Path('dgx_signbank')/path.relative_to(ROOT)),recursive=False)
    return len(set(sources))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True,type=Path);args=parser.parse_args()
    print(f'Packaged {package(args.output)} source files into {args.output.resolve()}')

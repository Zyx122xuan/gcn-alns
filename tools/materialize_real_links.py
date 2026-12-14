"""Store one lossless small-network JSON per frozen resource hash and check every pair."""
import json
from pathlib import Path
from gcnalns.config import load_config
from gcnalns.data.instance_builder import instance_from_dict,instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.data.protocol import load_protocol
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import file_hash,write_manifest
from tools.prepare_real import ROOT,P5,save_once


def main():
    protocol = load_protocol(ROOT/"protocol.json")
    cfg = load_config(P5/"real_config.yaml")
    registry = {}
    for entries in protocol["splits"].values():
        for entry in entries:
            key = entry["resource_sha256"]
            if key in registry:
                continue
            inst = instance_from_dict(load_json(entry["path"]))
            if inst.continuum.num_nodes > 60:
                continue
            path = Path("data/real/real_v1_links")/(key+".json")
            links = instance_to_dict(inst,materialize_links=True,cfg=cfg)["links"]
            save_once(path,json.dumps(links,separators=(",",":")).encode())
            factory = get_factory(inst,cfg)
            saved = load_json(path)
            n = inst.continuum.num_nodes
            if len(saved) != n*(n-1)//2:
                raise ValueError("Incomplete links")
            for pair,attrs in saved.items():
                link = factory.get(*map(int,pair.split(",")))
                if any(getattr(link,k)!=v for k,v in attrs.items()):
                    raise ValueError("Reconstructed link mismatch")
            registry[key] = file_hash(path)
    write_manifest(dict(protocol=protocol["sha256"],links=registry),P5/"links.json")
    print(len(registry),"materialized snapshots")


if __name__ == "__main__":
    main()

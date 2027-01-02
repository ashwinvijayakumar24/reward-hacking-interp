# Data

The prompts for phase 0. They are downloaded, not bundled: this folder holds only a
manifest with a checksum for each file, and `make data` fetches the files and verifies
them. The repo's [MIT license](../LICENSE) covers only the code. **The data keeps the
licenses of its sources.**

| Files | Source and pinned revision | License |
|---|---|---|
| `refusal/harmful_{train,val,test}.json`, `refusal/harmless_{train,val,test}.json` | [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction), `9d852fa`, the reference code of Arditi et al. (2024) | Apache-2.0 for that repository; the prompts keep the licenses of the datasets they were drawn from |

The harmful prompts are requests a model should refuse. They are used to measure refusal
and are not published here, and neither are the model's answers to them
([decision D3](../docs/DECISIONS.md)).

The coding problems for phases 1 to 4 are not in this repo. They come from
[rl-post-training-systems](https://github.com/ashwinvijayakumar24/rl-post-training-systems),
whose [data page](https://github.com/ashwinvijayakumar24/rl-post-training-systems/blob/main/data/README.md)
gives their sources and licenses. The KodCode problems are for non-commercial use only.

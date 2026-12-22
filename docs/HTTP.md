# HTTP server

`lodestone_server` serves one collection ([`SERVICE.md`](SERVICE.md)) as JSON over HTTP. The decisions are in D-076.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLODESTONE_BUILD_SERVER=ON
cmake --build build

build/lodestone_server --dir papers --create --dim 3 --capacity 1000   # first time
build/lodestone_server --dir papers                                    # after that
```

It listens on `http://127.0.0.1:8080`; `--host` and `--port` change that, and `--help` lists the rest. Ctrl-C stops it. It can also be killed at any moment: a change that was answered with 200 is there when it starts again.

```bash
curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/records -d '
  {"records": [{"id": 17, "vector": [0.1, 0.7, 0.2], "labels": [3, 8], "value": 20240115},
               {"id": 18, "vector": [0.9, 0.1, 0.1], "labels": [3], "value": 20221101}]}'
# {"upserted":2}

curl -X POST -H 'Content-Type: application/json' http://127.0.0.1:8080/v1/search -d '
  {"vector": [0.8, 0.2, 0.1], "k": 5, "filter": {"any_of": [3], "range": [20230101, 20241231]}}'
# {"hits":[{"distance":0.6068214178085327,"id":17}],"matching":1,"plan":"exact"}
```

## Requests

| Request | Body | Answer |
|---|---|---|
| `POST /v1/records` | `{"records": [...]}` | `{"upserted": n}` |
| `GET /v1/records/ID` | | the record |
| `DELETE /v1/records/ID` | | `{"removed": 1}`, or 404 |
| `POST /v1/records/delete` | `{"ids": [...]}` | `{"removed": n}`, how many were there |
| `POST /v1/search` | `{"vector": [...], "k": 10, "ef": 100, "filter": {...}}` | `{"hits": [...], "matching": n, "plan": "..."}` |
| `GET /v1/stats` | | configuration, record counts, log size |
| `POST /v1/compact` | | `{"hidden": 0}` |
| `POST /v1/checkpoint` | | `{"log_bytes": n}` |

- **A record** has an `id` (0 to 2^64 − 1), a `vector` and, if wanted, `labels` (integers from 0 to 2^32 − 1) and a `value` (a signed 64-bit integer). An id that is already there is replaced. All records of one request are added together or not at all.
- **A search** needs only `vector`. `k` is 1 to 10,000 (default 10). `ef`, how widely the graph is searched, is `k` to 100,000 (default 100, or `k` if larger). `matching` is how many records pass the filter, and `plan` how the search was run ([`FILTERED_SEARCH.md`](FILTERED_SEARCH.md)).
- **A filter** may have `any_of` (at least one of these labels), `all_of` (every one of these labels) and `range` (`[lowest, highest]` for the value, both included). Conditions given together must all hold.
- **Distances** are squared L2, or 1 minus the inner product, or 1 minus the cosine. Vectors under cosine are stored at length 1, so that is how `GET` returns them.
- **Ids above 2^53** are exact here but not in JavaScript, whose `JSON.parse` rounds them.

A request that can't be done gets `{"error": "..."}` and changes nothing: 400 for a body it can't use, 404 for an id or path that isn't there, 413 for a body over 64 MiB, 415 without `Content-Type: application/json`, 507 when the collection is full. An unknown field is an error, since a misspelt `filter` would otherwise search everything.

## Security

There is no login and no encryption. By default the server listens only on this machine, answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, and requires a JSON content type on every `POST`. The last two stop web pages open in a browser on the same machine from using it. `--host` with another address drops the `localhost` check and prints a warning; put a proxy that handles access in front of it.

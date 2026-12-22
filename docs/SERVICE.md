# Collections

`lodestone::Collection` holds records that can be added, replaced, removed and searched at the same time, and that survive a crash. The decisions are D-072 to D-075 in [`DECISIONS.md`](DECISIONS.md).

```cpp
#include "lodestone/collection.hpp"

using namespace lodestone;
auto c = Collection::create("papers", {.dim = 768, .metric = Metric::Cosine, .capacity = 100000});

const Record paper{.id = 17, .vector = embedding, .labels = {3, 8}, .value = 20240115};
c.upsert({&paper, 1});                                       // on disk when it returns
auto hits = c.search(query, 10, 100, {.any_of = {3}, .range = {{20230101, 20241231}}});
c.remove(std::vector<std::uint64_t>{17});
```

After a crash, `Collection::open("papers")` returns the collection with every change that was acknowledged.

## 1. What it promises

- A search sees each batch in full or not at all, and never waits for a write to finish.
- A change that returned is still there after the process is killed. With `sync` on (the default) it has also been forced to disk with `fsync`, so it survives a power cut as far as the disk keeps that promise.
- A change that was cut short is either wholly there after recovery or wholly absent.
- Damaged files are reported, with the file and position. Nothing is skipped silently.
- The same changes in the same order give the same state on every machine, byte for byte, whether applied once or replayed from the log.

## 2. Changing the graph while it is searched

One writer changes the graph. A neighbour list is an array of 32-bit words. The writer stores each with release order and readers load it with acquire order, so a reader that sees a new neighbour also sees that node's vector and links. A new node first receives its own links on every level and only then appears in other nodes' lists.

A reader can meet a list halfway through being rewritten and see some old and some new neighbours. Both are real nodes, so the walk stays valid; at worst it takes a different path, as any approximate search may.

New records are linked before they are visible: a search only returns slots in the set of visible records it took when it started. That set is replaced, never modified, by each change.

## 3. Deleting

A removed record leaves the visible set at once. Its node stays in the graph, because searches route through it. When hidden nodes pass a tenth of the graph, a compaction:

1. moves the entry point if it is hidden;
2. gives each node that links to hidden nodes a new list, chosen by the insert heuristic from its remaining neighbours and the neighbours reachable through the hidden ones;
3. reconnects nodes that would be left without links in or out;
4. waits until every search that started before step 3 has finished, then frees the slots.

The writer pauses for this; searches don't.

## 4. The log and snapshots

Every change is appended to the log, forced to disk, applied, and only then acknowledged. A snapshot holds the whole state at one sequence number and starts a new log. Opening loads the newest snapshot and replays the log after it.

If a write fails partway, it is cut off again. If `fsync` fails, the collection refuses further changes: some systems drop the unwritten data after a failed `fsync` and report success on the next.

An incomplete record at the end of the last log is what a crash leaves, so it is dropped. An incomplete record followed by a complete one can't come from a crash and is reported as damage. Damage to the very last record can't be told from an unfinished write and is treated as one.

## 5. File formats

All little-endian. Version 1.

**Log**, `log-<first sequence, 20 digits>.wal`:

| Bytes | Content |
|---|---|
| 8 | `LDSTWAL1` |
| 4 | version |
| 8 | sequence number of the first record |
| 4 | CRC-32C of the 20 bytes before |

then for each change:

| Bytes | Content |
|---|---|
| 4 | payload length |
| 4 | CRC-32C of the whole record except this field |
| 8 | sequence number |
| 1 | 1 upsert, 2 remove, 3 compact |
| n | payload |

An upsert's payload is a 32-bit count, then for each record its id (8), whether it has a value (1), the value (8), the label count (4), the labels (4 each) and the vector (4 per dimension). A removal's is a 32-bit count and the ids. A compaction has none.

**Snapshot**, `snapshot-<sequence, 20 digits>.lds`: `LDSTCOLL`, version (4), sequence (8), dimension (4), metric (4), M (4), efConstruction (4), seed (8), capacity (8), compaction share (8, double), the graph's length (8) and the graph in `HnswIndex`'s format, then for each slot its state (1: 0 free, 1 visible, 2 hidden), id (8), whether it has a value (1), value (8), label count (4) and labels, and last an FNV-1a hash of everything before it (8).

## 6. How it is tested and measured

[`tests/collection_test.cpp`](../tests/collection_test.cpp):

- 1,200 random changes compared with a plain map, with exact filtered searches checked against brute force.
- The graph checked for links to freed slots, repeated links and missing entry points.
- A log cut at every byte of its header and every few bytes after it, each recovering exactly the changes that were whole.
- A bit flipped at every fifth byte of a log, each reported unless it is in the last record.
- A process killed with `SIGKILL` 40 times while writing. Everything it had reported done must be there, and the state must hash the same as an uninterrupted run of the same changes.
- Four threads searching during 250 rounds of inserts, removals and compactions, under ThreadSanitizer in CI.
- The state after 300 changes pinned by hash, equal under GCC and MSVC.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLODESTONE_BUILD_SERVICE_BENCH=ON
cmake --build build
BENCH=build/lodestone_bench_service scripts/service_bench.sh results/service/run1
```

On 200,000 SIFT vectors, a single write takes 1.9 ms with its log forced to disk and 0.3 ms without. The median search is 13% slower beside a writer that never pauses. Opening takes 42 s from the log and 0.4 s from a snapshot. A compaction holds up the writer for about 10 s. The full results are in [`results/service/`](../results/service/README.md).

## 7. Limits

- Capacity is fixed when the collection is created, and its memory is reserved then.
- One writer at a time. Concurrent writes queue.
- A compaction runs inside the write that triggers it, which can take far longer than the others: about 10 s on 200,000 records of 128 dimensions.
- Building a filter's allow set takes time in proportion to the collection's size.
- Killing the process is tested; cutting the power is not.
- On Windows, creating and renaming files is not forced to disk separately, since the system offers no call for it.

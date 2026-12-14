#include <cstddef>
#include <cstdint>
#include <iostream>

#include "ANNchor/hnswlib/undo_log.h"

int main() {
    annchor::UndoLogManager logs(2);
    // (node, layer, deleted_neighbor, pruning_batch)
    logs.recordPrune(0, 0, 7, 10);
    logs.recordPrune(0, 2, 8, 12);
    logs.recordPrune(0, 1, 9, 11);

    const annchor::PruneRecord* records = nullptr;
    std::size_t count = logs.getRecoverRecords(0, 0, &records);
    if (count != 1 || records[0].old_neighbor != 7 ||
        records[0].pruning_batch != 10) {
        std::cerr << "layer-0 prune record was not preserved\n";
        return 1;
    }
    count = logs.getRecoverRecords(0, 2, &records);
    if (count != 1 || records[0].old_neighbor != 8 ||
        records[0].pruning_batch != 12) {
        std::cerr << "layer-2 prune record was not preserved\n";
        return 1;
    }
    count = logs.getRecoverRecords(0, 1, &records);
    if (count != 1 || records[0].old_neighbor != 9 ||
        records[0].pruning_batch != 11) {
        std::cerr << "layer-1 prune record was not preserved\n";
        return 1;
    }

    // A never-pruned layer and an out-of-range node both report no records.
    count = logs.getRecoverRecords(0, 3, &records);
    if (count != 0) {
        std::cerr << "unpruned layer should have no records\n";
        return 1;
    }
    count = logs.getRecoverRecords(2, 0, &records);
    if (count != 0) {
        std::cerr << "out-of-range node should have no records\n";
        return 1;
    }

    std::cout << "m1 undo log test ok\n";
    return 0;
}

/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "gc.h"
#include "storage.h"

typedef struct _Holder {
    OBJECT_HEAD
    Storage *storage;
} Holder;

typedef struct _MockEvent {
    int *complete;
} MockEvent;

static int allocations, releases, destroyed, synchronized;

/* gc.c references the runtime's metatype when scanning values. */
TypeObject type_type;

static void *mock_alloc(size_t size, size_t align, DeviceStream stream)
{
    (void)stream;
    allocations++;
    return aligned_alloc(align, size);
}

static void mock_free(void *ptr, DeviceStream stream)
{
    (void)stream;
    releases++;
    free(ptr);
}

static void mock_empty_cache(void) {}

static DeviceEvent mock_record(DeviceStream stream)
{
    MockEvent *event = malloc(sizeof(*event));
    assert(event);
    event->complete = stream;
    return event;
}

static int mock_query(DeviceEvent event) { return *((MockEvent *)event)->complete; }

static int mock_sync(DeviceEvent event)
{
    *((MockEvent *)event)->complete = 1;
    synchronized++;
    return 1;
}

static int mock_destroy(DeviceEvent event)
{
    destroyed++;
    free(event);
    return 1;
}

static const DeviceMemOps mem_ops = {
    .alloc = mock_alloc,
    .free = mock_free,
    .empty_cache = mock_empty_cache,
};

static const DeviceSyncOps sync_ops = {
    .event_record = mock_record,
    .event_query = mock_query,
    .event_sync = mock_sync,
    .event_destroy = mock_destroy,
};

static const DeviceBackend backend = {
    .mem_ops = &mem_ops,
    .sync_ops = &sync_ops,
};

static Device device = { .kind = DEVICE_CUDA, .index = 0, .backend = &backend };

static void holder_mark(Object *obj) { gc_mark(((Holder *)obj)->storage); }
static TypeObject holder_type = { .name = "Holder", ._mark = holder_mark };

static Holder *new_holder(Storage *storage)
{
    Holder *holder = gc_alloc_obj(holder);
    INIT_OBJECT_HEAD(holder, &holder_type, 0);
    holder->storage = storage;
    return holder;
}

int main(void)
{
    TValue stack[2] = { 0 };
    KoalaState ks = { .stack_base = stack, .stack_top = stack + 2 };
    gc_init();

    Storage *s = storage_new(16, 64, device);
    Holder *a = new_holder(s);
    storage_share(s);
    Holder *b = new_holder(s);
    stack[0] = obj_value(a);
    stack[1] = obj_value(b);
    gc_collect(&ks);
    assert(releases == 0 && storage_used(device) == 64);
    storage_release(a->storage);
    a->storage = NULL;
    stack[0] = nil_value;
    gc_collect(&ks);
    assert(releases == 0 && b->storage->data != NULL);
    stack[1] = nil_value;
    gc_collect(&ks);
    assert(releases == 1 && storage_used(device) == 0);

    int first = 0, second = 0;
    s = storage_new(16, 64, device);
    storage_record_stream(s, &first);
    storage_record_stream(s, &second);
    storage_release(s);
    gc_collect(&ks);
    assert(releases == 1 && destroyed == 0);
    first = 1;
    gc_collect(&ks);
    assert(releases == 1 && destroyed == 1);
    second = 1;
    gc_collect(&ks);
    assert(releases == 2 && destroyed == 2 && storage_used(device) == 0);

    s = storage_new(16, 64, device);
    first = 0;
    storage_record_stream(s, &first);
    a = new_holder(s);
    stack[0] = obj_value(a);
    first = 1;
    gc_collect(&ks);
    assert(releases == 2 && destroyed == 3 && a->storage->data != NULL);
    storage_release(a->storage);
    a->storage = NULL;
    stack[0] = nil_value;
    assert(releases == 3 && storage_used(device) == 0);
    gc_collect(&ks);

    s = storage_new(16, 64, device);
    first = 0;
    storage_record_stream(s, &first);
    gc_fini();
    assert(releases == 4 && destroyed == 4 && synchronized == 1 && first == 1);
    assert(allocations == releases);

    gc_init();
    s = storage_new(16, 64, device);
    first = 0;
    storage_record_stream(s, &first);
    first = 1;
    storage_release(s);
    assert(releases == 5 && destroyed == 5 && storage_used(device) == 0);
    gc_fini();

    gc_init();
    s = storage_new(16, 64, device);
    first = 0;
    second = 0;
    storage_record_stream(s, &first);
    first = 1;
    storage_record_stream(s, &second);
    assert(destroyed == 6);
    storage_release(s);
    gc_collect(&ks);
    assert(releases == 5);
    second = 1;
    gc_collect(&ks);
    assert(releases == 6 && destroyed == 7 && storage_used(device) == 0);
    gc_fini();
    puts("storage GC and async tests passed");
    return 0;
}

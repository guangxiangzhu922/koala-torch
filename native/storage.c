/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "storage.h"
#include <ctype.h>
#include <errno.h>
#include <stdlib.h>
#include "common.h"
#include "gc.h"

#ifdef __cplusplus
extern "C" {
#endif

static const size_t storage_default_max_size = (size_t)4 * 1024 * 1024 * 1024;

/* bytes and limits are tracked per device kind */
static size_t storage_used_size[DEVICE_NUM_KINDS];
static size_t storage_max_size[DEVICE_NUM_KINDS];
static int storage_max_parsed[DEVICE_NUM_KINDS];

static size_t storage_alloc_size(size_t nbytes, size_t align);

struct _StorageEvent {
    DeviceEvent event;
    StorageEvent *next;
};

typedef struct _StorageRoot {
    OBJECT_HEAD
    Storage *pending;
} StorageRoot;

static StorageRoot *storage_root;

static void storage_remove_pending(Storage *s)
{
    if (!s->pending) return;
    Storage **link = &storage_root->pending;
    while (*link && *link != s) link = &(*link)->pending_next;
    ASSERT(*link == s);
    *link = s->pending_next;
    s->pending_next = NULL;
    s->pending = 0;
}

static void storage_clear_events(Storage *s, int wait)
{
    const DeviceSyncOps *ops = s->device.backend->sync_ops;
    StorageEvent **link = &s->events;
    while (*link) {
        StorageEvent *entry = *link;
        int ready;
        if (wait) {
            if (!ops->event_sync(entry->event)) panic("storage: event synchronization failed");
            ready = 1;
        } else {
            ready = ops->event_query(entry->event);
            if (ready < 0) panic("storage: event query failed");
        }
        if (!ready) {
            link = &entry->next;
            continue;
        }
        if (!ops->event_destroy(entry->event)) panic("storage: event destruction failed");
        *link = entry->next;
        free(entry);
    }
}

static void storage_poll_pending(int mark)
{
    if (!storage_root) return;
    Storage **link = &storage_root->pending;
    while (*link) {
        Storage *s = *link;
        storage_clear_events(s, 0);
        if (s->events) {
            if (mark) gc_mark(s);
            link = &s->pending_next;
        } else {
            *link = s->pending_next;
            s->pending_next = NULL;
            s->pending = 0;
        }
    }
}

static void storage_root_mark(Object *obj)
{
    (void)obj;
    storage_poll_pending(1);
}

static void storage_root_free(Object *obj)
{
    (void)obj;
    storage_root = NULL;
}

static TypeObject storage_root_type = {
    .name = "StorageRoot",
    ._mark = storage_root_mark,
    ._free = storage_root_free,
};

static void storage_finalize(Object *obj)
{
    Storage *s = (Storage *)obj;
    if (s->events) storage_clear_events(s, 1);
    storage_remove_pending(s);
    if (s->data) {
        ASSERT(s->device.kind < DEVICE_NUM_KINDS);
        storage_used_size[s->device.kind] -= storage_alloc_size(s->nbytes, s->align);
        s->device.backend->mem_ops->free(s->data, NULL);
        s->data = NULL;
    }
}

static TypeObject storage_type = {
    .name = "Storage",
    ._free = storage_finalize,
};

/* bytes, or with K/M/G suffix */
static size_t storage_parse_size(const char *s)
{
    char *end;
    errno = 0;
    unsigned long long n = strtoull(s, &end, 10);
    if (errno || end == s) panic("storage: invalid KOALA_STORAGE_MAX '%s'", s);

    int shift = 0;
    switch (toupper((unsigned char)*end)) {
        case 'K':
            shift = 10;
            end++;
            break;
        case 'M':
            shift = 20;
            end++;
            break;
        case 'G':
            shift = 30;
            end++;
            break;
        default:
            break;
    }
    if (*end || n == 0 || n > (SIZE_MAX >> shift)) {
        panic("storage: invalid KOALA_STORAGE_MAX '%s'", s);
    }
    return (size_t)n << shift;
}

static size_t storage_load_max(uint8_t kind)
{
    if (storage_max_parsed[kind]) return storage_max_size[kind];
    storage_max_parsed[kind] = 1;
    storage_max_size[kind] = storage_default_max_size;
    const char *max = getenv("KOALA_STORAGE_MAX");
    if (max) storage_max_size[kind] = storage_parse_size(max);
    return storage_max_size[kind];
}

/* a data area is rounded up to `align`, and never smaller than one alignment unit */
static size_t storage_alloc_size(size_t nbytes, size_t align)
{
    if (nbytes <= align) return align;
    return ((nbytes + align - 1) / align) * align;
}

Storage *storage_new(size_t nbytes, size_t align, Device dev)
{
    /* the device allocators want a power of two of at least sizeof(void *) */
    ASSERT(align >= 16 && (align & (align - 1)) == 0);
    if (dev.kind >= DEVICE_NUM_KINDS) panic("storage: invalid device kind %d", dev.kind);

    const DeviceBackend *backend = dev.backend;
    if (!backend || !backend->mem_ops) {
        panic("storage: no backend for device kind %d", dev.kind);
    }

    if (nbytes > SIZE_MAX - (align - 1)) panic("storage: allocation size overflow");
    storage_poll_pending(0);
    size_t size = storage_alloc_size(nbytes, align);
    size_t max_size = storage_load_max(dev.kind);
    size_t used_size = storage_used_size[dev.kind];
    if (size > max_size || used_size > max_size - size) {
        /* let the device hand back whatever it cached, then try once more */
        backend->mem_ops->empty_cache();
        used_size = storage_used_size[dev.kind];
        if (size > max_size || used_size > max_size - size) {
            panic(
                "storage: out of memory on %s, used %zu + %zu bytes exceeds max %zu bytes, "
                "call gc.collect() or free the tensors, or raise KOALA_STORAGE_MAX",
                backend->info_ops->name(dev.index), used_size, size, max_size);
        }
    }

    Storage *s = gc_alloc_obj(s);
    INIT_OBJECT_HEAD(s, &storage_type, 0);

    s->data = backend->mem_ops->alloc(size, align, NULL);
    if (!s->data) panic("storage: device allocation of %zu bytes failed", size);
    s->nbytes = nbytes;
    s->align = align;
    s->device = dev;
    storage_used_size[dev.kind] += size;
    return s;
}

void storage_share(Storage *s)
{
    ASSERT(s != NULL);
    s->shared = 1;
}

void storage_release(Storage *s)
{
    if (!s || s->shared) return;
    if (s->events) storage_clear_events(s, 0);
    if (s->events) return;
    storage_finalize((Object *)s);
    gc_free(s);
}

void storage_record_stream(Storage *s, DeviceStream stream)
{
    ASSERT(s != NULL && s->data != NULL);
    if (s->device.kind == DEVICE_CPU) return;

    const DeviceSyncOps *ops = s->device.backend->sync_ops;
    if (!ops || !ops->event_record || !ops->event_query || !ops->event_sync || !ops->event_destroy)
        panic("storage: device does not support asynchronous events");

    if (!storage_root) {
        storage_root = gc_alloc_perm_obj(storage_root, 1);
        INIT_OBJECT_HEAD(storage_root, &storage_root_type, 0);
    }
    if (s->events) storage_clear_events(s, 0);
    StorageEvent *entry = malloc(sizeof(*entry));
    if (!entry) panic("storage: event allocation failed");
    entry->event = ops->event_record(stream);
    if (!entry->event) panic("storage: event recording failed");
    entry->next = s->events;
    s->events = entry;
    if (!s->pending) {
        s->pending_next = storage_root->pending;
        storage_root->pending = s;
        s->pending = 1;
    }
}

size_t storage_used(Device dev)
{
    ASSERT(dev.kind < DEVICE_NUM_KINDS);
    return storage_used_size[dev.kind];
}

size_t storage_max(Device dev)
{
    ASSERT(dev.kind < DEVICE_NUM_KINDS);
    return storage_load_max(dev.kind);
}

#ifdef __cplusplus
}
#endif
/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_STORAGE_H_
#define _KOALA_STORAGE_H_

#include "device.h"
#include "object.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The data block behind a tensor.
 *
 * One GC-managed owner per allocation. Tensor heads and views mark the same Storage;
 * the data area lives outside the GC heap and is released by its device backend.
 */
typedef struct _StorageEvent StorageEvent;
typedef struct _Storage {
    OBJECT_HEAD
    void *data;
    size_t nbytes;
    size_t align;
    Device device;
    int shared;
    StorageEvent *events;
    struct _Storage *pending_next;
    int pending;
} Storage;

/*
 * A storage of `nbytes` zeroed bytes aligned to `align`, a power of two of at least 16,
 * on `dev`. The header is a GC object; the device data counts against storage_max().
 */
Storage *storage_new(size_t nbytes, size_t align, Device dev);

/* Call before a second tensor head is made to refer to this storage. The flag is
 * permanent: shared storage is reclaimed by GC, never by an individual tensor. */
void storage_share(Storage *s);

/* Drop a tensor's reference, releasing an unshared, idle storage immediately. */
void storage_release(Storage *s);

/* Record after every asynchronous read or write, for every participating storage.
 * The event remains owned by the storage until complete. Calls and collection must
 * run on the GC's single mutator thread, without collection between submission and
 * recording. A pending storage remains rooted until all its events complete. */
void storage_record_stream(Storage *s, DeviceStream stream);

/* bytes held by the data areas of `dev` */
size_t storage_used(Device dev);

/* the budget of `dev`: KOALA_STORAGE_MAX, 4G by default */
size_t storage_max(Device dev);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_STORAGE_H_ */
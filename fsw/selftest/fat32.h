// Formats a microSD card the way sensor-fw needs it: an MBR with one FAT32 partition.
// Needs `sector`, sd_read(), sd_write(), le32(), put32() and now_ms() from the file that includes it.
#pragma once

#define FAT32_START 8192u    // 4 MB, where SD cards have their partition
#define FAT32_RESERVED 32u   // sectors before the first FAT

static bool sector_signed(void) {
    return sector[510] == 0x55u && sector[511] == 0xAAu;
}

static void sector_clear(void) {
    for (unsigned i = 0; i < sizeof sector; i++) sector[i] = 0;
}

static void sector_text(unsigned at, const char *text) {
    while (*text) sector[at++] = (uint8_t)*text++;
}

// The partition sensor-fw would use: the first FAT32 one in the MBR. False if a read fails.
static bool fat32_find(bool *found) {
    *found = false;
    if (!sd_read(0)) return false;
    if (!sector_signed()) return true;
    for (const uint8_t *entry = &sector[446]; entry < &sector[510]; entry += 16) {
        if (entry[4] != 0x0Bu && entry[4] != 0x0Cu) continue;
        if (!sd_read(le32(&entry[8]))) return false;
        *found = sector_signed() && sector[82] == 'F' && sector[83] == 'A' && sector[84] == 'T';
        return true;
    }
    return true;
}

static bool fat32_format(uint32_t card_sectors) {
    uint32_t size = card_sectors - FAT32_START;
    uint32_t cluster = card_sectors > (1u << 27) ? 128u : 64u;  // 64 KB above 64 GB, else 32 KB
    // Each FAT sector has 128 entries. The first two entries are not clusters.
    uint32_t fat = (size - FAT32_RESERVED + 2u * cluster + 128u * cluster + 1u) / (128u * cluster + 2u);
    uint32_t clusters = (size - FAT32_RESERVED - 2u * fat) / cluster;

    // The old partition tables go first and the new one comes last, so that an
    // interrupted run is not taken for a formatted card.
    sector_clear();
    if (!sd_write(0, 34) || !sd_write(FAT32_START, FAT32_RESERVED + 2u * fat + cluster)) return false;

    put32(&sector[0], 0x0FFFFFF8u);
    put32(&sector[4], 0x0FFFFFFFu);
    put32(&sector[8], 0x0FFFFFFFu);  // the root directory, one cluster
    if (!sd_write(FAT32_START + FAT32_RESERVED, 1) || !sd_write(FAT32_START + FAT32_RESERVED + fat, 1)) return false;

    sector_clear();
    put32(&sector[0], 0x41615252u);
    put32(&sector[484], 0x61417272u);
    put32(&sector[488], clusters - 1u);  // free
    put32(&sector[492], 3);              // next free
    put32(&sector[508], 0xAA550000u);
    if (!sd_write(FAT32_START + 1u, 1) || !sd_write(FAT32_START + 7u, 1)) return false;

    sector_clear();
    sector_text(0, "\xEB\x58\x90MSWIN4.1");
    put32(&sector[11], 512u | cluster << 16 | FAT32_RESERVED << 24);
    sector[16] = 2;     // FATs
    sector[21] = 0xF8;  // fixed disk
    sector[24] = 63;    // sectors per track
    sector[26] = 255;   // heads
    put32(&sector[28], FAT32_START);
    put32(&sector[32], size);
    put32(&sector[36], fat);
    put32(&sector[44], 2);          // root directory cluster
    put32(&sector[48], 1u | 6u << 16);  // FSInfo, backup boot sector
    sector[64] = 0x80;
    sector[66] = 0x29;
    put32(&sector[67], card_sectors ^ now_ms());  // volume ID
    sector_text(71, "NO NAME    FAT32   ");
    sector[510] = 0x55;
    sector[511] = 0xAA;
    if (!sd_write(FAT32_START, 1) || !sd_write(FAT32_START + 6u, 1)) return false;

    sector_clear();
    put32(&sector[446], 0xFFFFFE00u);  // not bootable, addressed by LBA
    put32(&sector[450], 0xFFFFFE0Cu);  // FAT32, LBA
    put32(&sector[454], FAT32_START);
    put32(&sector[458], size);
    sector[510] = 0x55;
    sector[511] = 0xAA;
    return sd_write(0, 1);
}

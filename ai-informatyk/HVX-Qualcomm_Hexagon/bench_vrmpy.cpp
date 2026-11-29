#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

extern "C" {
    #include <hexagon_types.h>
    #include <hexagon_protos.h>
    #include "HAP_perf.h"
    #include "qurt.h"
}

// Program tesotwany na Arduino VENTUNO Q
// 1 miliard iteracji * 256 operacji (128 mnożeń + 128 dodawań) = 256 GOPS na wątek
const uint64_t ITERATIONS = 1000000000ULL;

struct ThreadArg {
    int thread_id;
    int32_t result_check;
};

void hvx_worker(void* arg) {
    ThreadArg* t_arg = (ThreadArg*)arg;

    // Alokacja lokalnego bufora wyrównanego do 128 bajtów dla każdego wątku
    uint8_t* buf = (uint8_t*)memalign(128, 128 * 2);
    for (int i = 0; i < 128; i++) {
        buf[i]       = 1; // uint8 = 1
        buf[128 + i] = 2; // int8  = 2
    }

    HVX_Vector reg_u8  = *((HVX_Vector*)(buf));
    HVX_Vector reg_s8  = *((HVX_Vector*)(buf + 128));
    HVX_Vector reg_acc = Q6_V_vzero();

    // Główna pętla obliczeniowa: 256 operacji INT8 MAC na każdą iterację
    for (uint64_t i = 0; i < ITERATIONS; ++i) {
        reg_acc = Q6_Vw_vrmpyacc_VwVubVb(reg_acc, reg_u8, reg_s8);
    }

    // Zapisujemy wynik do bufora i wyciągamy pierwszą wartość kontrolną int32
    *((HVX_Vector*)(buf)) = reg_acc;
    t_arg->result_check = *((int32_t*)buf);

    free(buf);
    qurt_thread_exit(0);
}

int main() {
    // --- TEST 1: 1 WĄTEK (1x HVX) ---
    ThreadArg arg1 = {0, 0};
    qurt_thread_attr_t attr1;
    qurt_thread_t tid1;
    void* stack1 = memalign(128, 16384);

    qurt_thread_attr_init(&attr1);
    qurt_thread_attr_set_name(&attr1, (char*)"hvx_t0");
    qurt_thread_attr_set_stack_addr(&attr1, stack1);
    qurt_thread_attr_set_stack_size(&attr1, 16384);
    qurt_thread_attr_set_priority(&attr1, 100);

    uint64_t t1_start_us     = HAP_perf_get_time_us();
    uint64_t t1_start_cycles = HAP_perf_get_pcycles();

    qurt_thread_create(&tid1, &attr1, hvx_worker, &arg1);
    int status;
    qurt_thread_join(tid1, &status);

    uint64_t t1_end_cycles = HAP_perf_get_pcycles();
    uint64_t t1_end_us     = HAP_perf_get_time_us();
    free(stack1);

    double t1_sec  = (t1_end_us - t1_start_us) / 1000000.0;
    double t1_ops  = (double)ITERATIONS * 256.0;
    double t1_gops = (t1_ops / t1_sec) / 1e9;

    // --- TEST 2: 4 WĄTKI RÓWNOLEGLE (4x HVX) ---
    const int NUM_THREADS = 4;
    ThreadArg args[NUM_THREADS];
    qurt_thread_t tids[NUM_THREADS];
    void* stacks[NUM_THREADS];

    for (int t = 0; t < NUM_THREADS; ++t) {
        args[t] = {t, 0};
        stacks[t] = memalign(128, 16384);
    }

    uint64_t t4_start_us     = HAP_perf_get_time_us();
    uint64_t t4_start_cycles = HAP_perf_get_pcycles();

    for (int t = 0; t < NUM_THREADS; ++t) {
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, (char*)"hvx_worker");
        qurt_thread_attr_set_stack_addr(&attr, stacks[t]);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, 100);
        qurt_thread_create(&tids[t], &attr, hvx_worker, &args[t]);
    }

    for (int t = 0; t < NUM_THREADS; ++t) {
        qurt_thread_join(tids[t], &status);
    }

    uint64_t t4_end_cycles = HAP_perf_get_pcycles();
    uint64_t t4_end_us     = HAP_perf_get_time_us();

    for (int t = 0; t < NUM_THREADS; ++t) free(stacks[t]);

    double t4_sec  = (t4_end_us - t4_start_us) / 1000000.0;
    double t4_ops  = (double)ITERATIONS * 256.0 * NUM_THREADS; // 1.024 biliona operacji!
    double t4_gops = (t4_ops / t4_sec) / 1e9;

    // --- ZAPIS WYNIKÓW ---
    FILE* f = fopen("wynik_vrmpy.txt", "w");
    if (f) {
        fprintf(f, "=== BENCHMARK INT8 VRMPY (256 ops/instrukcje) ===\n\n");
        fprintf(f, "[1 WATEK - 1x HVX]\n");
        fprintf(f, "Czas wykonania:   %.4f s\n", t1_sec);
        fprintf(f, "Cykle/iteracje:   %.2f cyklu\n", (double)(t1_end_cycles - t1_start_cycles) / ITERATIONS);
        fprintf(f, "Wydajnosc 1xHVX:  %.2f GOPS\n\n", t1_gops);

        fprintf(f, "[4 WATKI ROWNOLEGLE - 4x HVX]\n");
        fprintf(f, "Czas wykonania:   %.4f s (przy 4x wiekszej pracy!)\n", t4_sec);
        fprintf(f, "Cykle/iteracje:   %.2f cyklu (na cala czworke)\n", (double)(t4_end_cycles - t4_start_cycles) / ITERATIONS);
        fprintf(f, "Wydajnosc 4xHVX:  %.2f GOPS\n", t4_gops);
        fprintf(f, "Skalowanie:       %.2fx szybciej\n", t4_gops / t1_gops);
        fclose(f);
    }

    return 0;
}

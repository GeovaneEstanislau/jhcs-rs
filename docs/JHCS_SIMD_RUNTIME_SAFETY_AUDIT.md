# 🛡️ JHCS — Auditoria de Segurança em Tempo de Execução SIMD & FPU

> **Componente:** `jhcs-backend-simd`
> **Escopo:** Detecção de instruções, preservação de registradores e limites de execução
> **Classificação:** **PARCIAL (dispatch host verificado; SIMD no alvo `unknown-none` desabilitado; AVX2 bloqueado no Jinn)**

---

## 1. Mapeamento de Instruções e Detecção Dinâmica

O `jhcs-backend-simd` implementa dois caminhos de detecção na função `detect_avx2_fma()`:

### 1.1. Modo `std` (Host Windows / Linux)
- Utiliza as macros oficiais do compilador Rust:
  `is_x86_feature_detected!("avx2")` e `is_x86_feature_detected!("fma")`.
- **Comportamento:** O runtime da biblioteca padrão do Rust verifica não apenas as folhas CPUID `0x01` e `0x07`, mas também executa `_xgetbv(0)` para garantir que o sistema operacional tenha ativado o suporte a estados estendidos no registrador `XCR0`.
- **Status no Host:** **PASS (100% Seguro)**.

### 1.2. Modo `no_std`
- Em alvos x86_64 que permitem as funções SIMD, `crates/jhcs-backend-simd/src/ops.rs`:
  ```rust
  let res = core::arch::x86_64::__cpuid(1);
  let has_osxsave = (res.ecx & (1 << 27)) != 0;
  let has_avx = (res.ecx & (1 << 28)) != 0;
  if has_osxsave && has_avx {
      let xcr0 = unsafe { core::arch::x86_64::_xgetbv(0) };
      if xcr0 & 0x7 != 0x7 {
          return (false, false);
      }
      let res7 = core::arch::x86_64::__cpuid_count(7, 0);
      let has_avx2 = (res7.ebx & (1 << 5)) != 0;
      let has_fma = (res.ecx & (1 << 12)) != 0;
      (has_avx2, has_fma)
  } else {
      (false, false)
  }
  ```
- A implementação atual verifica `OSXSAVE` e `AVX`, executa `XGETBV(0)` e exige `XCR0 & 0x7 == 0x7` antes de aceitar AVX2/FMA. A afirmação anterior desta auditoria de que `XGETBV` faltava estava desatualizada e incorreta.
- O alvo Rust `x86_64-unknown-none` declara ABI `soft-float` e desabilita SSE/AVX. O compilador atual reporta a incompatibilidade de `target_feature` nesse alvo (Rust issue [#117938](https://github.com/rust-lang/rust/issues/117938)). Por isso, o crate usa fallback escalar nesse alvo; a detecção de CPU continua disponível, mas não é tratada como autorização para executar kernels que o alvo não compila.
- Em builds hosted, o dispatch SIMD continua condicionado à detecção em runtime. A feature `force-scalar` permite testar os mesmos entry points pelo fallback escalar.

---

## 2. Preservação de Contexto e Troca de Tarefas no Jinn Microkernel

A auditoria inspecionou diretamente os arquivos de escalonamento e FPU do microkernel Jinn (`src/fpu.rs` e `src/scheduler.rs`):

```rust
// D:\Projetos\Jinn\src\fpu.rs
pub unsafe fn fxsave64(state: *mut FpuState) {
    core::arch::asm!("fxsave64 [{0}]", in(reg) state);
}
```

### Análise de preservação de estado:
1. O Jinn OS utiliza atualmente a instrução legada de 64 bits **`fxsave64` / `fxrstor64`** para salvar e restaurar o estado numérico das tarefas preemptadas.
2. A especificação do Intel Software Developer's Manual (SDM Vol. 1, Seção 10.5.1) determina que `fxsave64` salva estritamente:
   - x87 FPU / MMX
   - Registradores `XMM0` a `XMM15` (128 bits cada).
3. **`fxsave64` NÃO SALVA a metade superior (bits 128..255) dos registradores `YMM0..YMM15`.**
4. **Consequência Crítica:** Se uma tarefa do JHCS no Jinn OS executar cálculos AVX2 (que utilizam registradores `YMM`) e sofrer preempção pelo timer PIT/APIC ou por troca de contexto IPC:
   - Apenas os primeiros 128 bits de cada acumulador serão salvos na struct `Task`.
   - A metade superior de 128 bits será **silenciosamente corrompida**, produzindo anomalias numéricas catastróficas ou corrupção de memória.

- **SSE2 (128 bits):** O estado XMM cabe no formato `fxsave64`; isso não constitui, por si só, uma auditoria de segurança completa do escalonador. A integração atual de Ring 3 é limitada a SSE2.
- **AVX2 (256 bits):** **BLOQUEADO NO JINN** até que o kernel implemente e valide XSAVE/XRSTOR, habilite o estado AVX em XCR0 e preserve os registradores YMM entre trocas de contexto (IMP-06).
- O fallback escalar do crate no alvo `x86_64-unknown-none` decorre do ABI `soft-float` do target Rust. Ele não comprova nem substitui a configuração SSE2 usada pela integração Ring 3 do Jinn.

---

## 3. Segurança de Alinhamento e Manipulação de Memória

- Os kernels SIMD implementados em `crates/jhcs-backend-simd/src/matmul.rs` e `ops.rs` utilizam sistematicamente instruções de carga/descarga desalinhadas:
  - `_mm_loadu_ps` / `_mm_storeu_ps` (SSE2)
  - `_mm256_loadu_ps` / `_mm256_storeu_ps` (AVX2)
- **Vantagem de Robustez:** O uso de variantes `u` (unaligned) previne a ocorrência da exceção `#GP` (General Protection Fault), que ocorre em CPUs x86 quando instruções alinhadas (`_mm_load_ps`) recebem ponteiros fora do limite de 16 ou 32 bytes.
- **Alinhamento Recomendado:** Apesar da tolerância a ponteiros desalinhados, o `BufferDescriptor` do JHCS adota alinhamento canônico de **64 bytes** (tamanho da linha de cache L1/L2), evitando perdas de desempenho por travessia de borda de linha (*cache-line splits*).

---

## 4. Conclusão da Auditoria SIMD

| Recurso | Host (Win/Linux) | Jinn OS (Bare-Metal) | Decisão de Homologação |
|---|:---:|:---:|---|
| **SSE2 (128 bits)** | Dispatch host disponível | Usado em Ring 3 conforme integração atual | Não implica homologação de segurança; o estado XMM é coberto por FXSAVE. |
| **AVX2/FMA (256 bits)** | CPUID, OSXSAVE e XCR0 verificados antes do dispatch | **BLOCKED** até IMP-06 | Não inferir suporte no Jinn a partir de host ou QEMU. |
| **`x86_64-unknown-none`** | N/A | Fallback escalar no crate | Target soft-float não admite as funções `target_feature` SIMD atuais. |
| **Detecção CPUID** | Usa macros Rust com `std` | Usa CPUID + XGETBV em `no_std` compatível | XGETBV só é executado após verificar OSXSAVE. |

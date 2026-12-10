# Preparação para publicação no crates.io

**Estado:** preparação local. O mantenedor escolheu Apache-2.0 e os manifests e
pacotes foram alinhados a essa decisão. Nenhum crate foi publicado, nenhum token
foi criado ou usado e nenhum Trusted Publisher foi configurado.

## Conclusão

Os três crates compilam e passam os testes locais descritos abaixo. A
inconsistência de licença foi resolvida conforme decisão do mantenedor:
manifests declaram `Apache-2.0` e cada pacote inclui o texto da licença. A
validação completa de publicação para CPU e SIMD continua bloqueada até que
`jhcs-core` exista no registry. Nenhuma publicação real foi autorizada ou
executada.

## Nomes e ordem

Consulta somente leitura ao endpoint público de crates.io: os cinco nomes
abaixo retornaram HTTP 404. Uma tentativa separada de `curl` recebeu HTTP 403
da rede local; por isso, a conclusão usa os status 404 do endpoint acessado
pelo fetch público. Um 404 indica que os nomes não estavam registrados na
consulta, não que estejam reservados.

| Nome | Resultado da consulta |
|---|---|
| `jhcs-core` | HTTP 404 |
| `jhcs-backend-cpu` | HTTP 404 |
| `jhcs-backend-simd` | HTTP 404 |
| `jhcs-broker` | HTTP 404 |
| `jhcs-backend-wgpu` | HTTP 404 |

Reconsultar os cinco nomes imediatamente antes de publicar.

Ordem proposta, baseada nas dependências declaradas:

1. `jhcs-core` — sem dependências.
2. `jhcs-backend-cpu` — depende de `jhcs-core`.
3. `jhcs-backend-simd` — depende de `jhcs-core`; usa também `jhcs-backend-cpu`
   como dependência de desenvolvimento.

As versões presentes nos manifests são `0.1.0`; são propostas, não uma decisão
de release aprovada.

## Metadados dos crates

| Campo | `jhcs-core` | `jhcs-backend-cpu` | `jhcs-backend-simd` |
|---|---|---|---|
| Description | Core abstraction layer for Jinn Heterogeneous Compute Service (JHCS) | Scalar reference backend for JHCS (baseline execution and numerical verification) | Runtime-dispatched x86 SIMD backend for JHCS with a scalar fallback |
| License declarada | `Apache-2.0` | `Apache-2.0` | `Apache-2.0` |
| Repository / README | Repositório JHCS / `README.md` do crate | Repositório JHCS / `README.md` do crate | Repositório JHCS / `README.md` do crate |
| Keywords | `compute`, `dag`, `heterogeneous`, `no-std` | `compute`, `cpu`, `no-std`, `numerics`, `scalar` | `avx2`, `compute`, `fma`, `no-std`, `simd` |
| Categories | `data-structures`, `no-std` | `algorithms`, `no-std` | `algorithms`, `hardware-support`, `no-std` |
| `rust-version` | `1.84` | `1.84` | `1.84` |
| docs.rs | `no-default-features = true` | `no-default-features = true` | `no-default-features = true` |
| Publicação | `publish = ["crates-io"]` | `publish = ["crates-io"]` | `publish = ["crates-io"]` |

O MSRV declarado de 1.84 foi testado: os testes unitários dos três crates e o
check `no_std` para `x86_64-unknown-none` passaram com Rust 1.84.0. O teste
forçado pelo feature `force-scalar` também passou (9/9 testes unitários). O
doctest com Rust 1.84 não conseguiu linkar por falta das bibliotecas MinGW
(`crt2.o`, `kernel32` e outras) neste ambiente; os doctests passaram com
nightly. Isso valida 1.84 como baseline testado, não prova que versões mais
antigas também não funcionem.

## Licença escolhida e verificada

O mantenedor escolheu `Apache-2.0`. Os três manifests agora declaram essa
licença e cada crate contém `LICENSE-APACHE`, copiado sem alterações do
[`LICENSE`](../LICENSE) Apache-2.0 da raiz. Os hashes SHA-256 das três cópias
foram comparados e são idênticos ao arquivo de origem. `cargo package --list`
confirma a inclusão em todos os pacotes.

## Checklist por crate

| Crate | Estado | Pronto | Pendente/bloqueado |
|---|---|---|---|
| `jhcs-core` | Pendente | Metadados, README, exemplo, testes, licença empacotada e dry-run passaram. | Aprovação da versão inicial e autorização da publicação manual; reconfirmar o nome antes do release. |
| `jhcs-backend-cpu` | Bloqueado | Metadados, README, exemplo, testes e inclusão da licença verificados. | Dry-run completo depende de `jhcs-core` publicado; versão e autorização do release pendentes. |
| `jhcs-backend-simd` | Bloqueado | Metadados, README, exemplo, testes, fallback forçado e inclusão da licença verificados. | Dry-run completo depende de `jhcs-core` publicado; versão e autorização do release pendentes. |

## Arquivos empacotados e dry-runs

`cargo package --list` foi executado para cada crate. As listas continham:

- `jhcs-core`: 14 arquivos, incluindo `LICENSE-APACHE`, manifest, lockfile,
  README e fontes;
- `jhcs-backend-cpu`: 9 arquivos, incluindo `LICENSE-APACHE`, manifest,
  lockfile, README e fontes;
- `jhcs-backend-simd`: 9 arquivos, incluindo `LICENSE-APACHE`, manifest,
  lockfile, README e fontes.

Não apareceram benchmarks pesados, dados, logs ou segredos. Nenhuma lista
continha uma licença MIT, que não é declarada nem oferecida pelos crates.

Os `cargo publish --dry-run --allow-dirty` foram executados com um `CARGO_HOME`
temporário vazio e sem variáveis de ambiente de token; o diretório temporário
foi removido depois. Nenhum `cargo login` ou upload real foi executado.

| Ordem | Resultado do dry-run |
|---|---|
| `jhcs-core` | Exit 0. Empacotou 14 arquivos, 41.7 KiB (10.9 KiB comprimidos), incluindo `LICENSE-APACHE`, verificou o pacote e abortou o upload por ser dry-run. A saída está muito abaixo do limite de 10 MB por pacote. |
| `jhcs-backend-cpu` | Exit 101 antes de gerar o arquivo do pacote: `no matching package named jhcs-core found` no índice crates.io. |
| `jhcs-backend-simd` | Exit 101 antes de gerar o arquivo do pacote: `no matching package named jhcs-core found` no índice crates.io. |

Os dois erros dos crates dependentes são esperados antes da publicação do
pré-requisito, não evidência de falha de compilação. Como publicar é irreversível
(uma versão só pode ser yanked), não foi feita publicação para desbloquear os
dry-runs. Os tamanhos comprimidos de CPU e SIMD permanecem não medidos por
`cargo publish --dry-run`.

## Alterações e validação

- READMEs adicionados aos três crates, com instalação proposta, exemplo,
  limitações, estado alpha, relação com Jinn e nota de desenvolvimento
  assistido por IA. Os exemplos de documentação passaram nos doctests nightly.
- `jhcs-backend-simd` mantém a detecção runtime e agora exercita também o
  fallback por `force-scalar`; no alvo `x86_64-unknown-none`, usa o fallback
  escalar devido à ABI `soft-float` incompatível com as funções `target_feature`.
- A auditoria SIMD foi atualizada: documenta CPUID/OSXSAVE/XGETBV, o fallback
  do target `unknown-none` e que o Ring 3 do Jinn usa SSE2; AVX2/FMA depende de
  XSAVE/XRSTOR (IMP-06).
- O CI já existente cobre Ubuntu e Windows; foi adicionada a execução do
  feature `force-scalar`. O run anterior no PR passou; esta atualização de
  licença requer uma nova execução antes do merge.

Resultados locais no Windows (GNU):

| Comando | Resultado |
|---|---|
| `cargo +nightly fmt --all -- --check` | Passou |
| `cargo +nightly clippy -p jhcs-core -p jhcs-backend-cpu -p jhcs-backend-simd --all-targets -- -D warnings` | Passou, sem warnings |
| `cargo +nightly doc -p jhcs-core -p jhcs-backend-cpu -p jhcs-backend-simd --no-deps` | Passou, sem warnings |
| `cargo +nightly check --workspace --all-targets` | Passou |
| `cargo +nightly test --workspace --exclude jhcs-platform-jinn` | Passou, incluindo testes dos backends, broker, WGPU crate e doctests |
| Testes unitários Rust 1.84.0 dos três crates | Core 6/6, CPU 6/6, SIMD 8/8 |
| `cargo +1.84 test -p jhcs-backend-simd --features force-scalar --lib` | SIMD 9/9 |
| Rust 1.84 `check` dos três crates para `x86_64-unknown-none --no-default-features` | Passou |

`cargo-audit` e `cargo-deny` não estão instalados; não foram executados.

## Decisões e pendências

- [x] Alinhar os três crates à licença Apache-2.0 escolhida e verificar as
  cópias em `cargo package --list`.
- [ ] Reconfirmar disponibilidade dos cinco nomes imediatamente antes do release.
- [ ] Aprovar ou alterar a versão inicial proposta `0.1.0`.
- [ ] Aprovar a publicação inicial manual, em ordem, após os bloqueios acima.
- [ ] Depois de uma versão inicial de cada crate, configurar Trusted Publishing
  e aprovação manual no ambiente protegido, conforme
  [`RASCUNHO_TRUSTED_PUBLISHING.md`](RASCUNHO_TRUSTED_PUBLISHING.md).
- [ ] Confirmar que os checks remotos do PR estão verdes antes de mergear.

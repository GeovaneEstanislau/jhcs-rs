# Rascunho: bootstrap e Trusted Publishing

**Este documento é um plano, não um workflow ativo.** Nada foi publicado,
nenhum token foi criado ou usado, e nenhum segredo ou ambiente foi configurado.

## Pré-condições

1. Resolver a decisão de licença e verificar com `cargo package --list` que
   cada crate contém os textos de licença corretos.
2. Reconfirmar os nomes no crates.io e aprovar as versões.
3. Manter a ordem `jhcs-core` → `jhcs-backend-cpu` → `jhcs-backend-simd`.
4. Obter checks verdes no PR de preparação.

## Bootstrap inicial

A documentação oficial de Trusted Publishing informa que o crate precisa ter
uma versão publicada antes de se configurar um Trusted Publisher. Portanto, o
primeiro release de cada crate deve ser um bootstrap manual, sequencial e
aprovado pelo mantenedor:

1. Criar um token de API com o menor escopo disponível para publicar crates
   novos. O mantenedor cria e usa esse token localmente; não deve compartilhá-lo
   no chat, no repositório ou em logs.
2. Usar Cargo localmente para publicar a versão inicial de `jhcs-core`; depois
   repetir para `jhcs-backend-cpu` e `jhcs-backend-simd`, respeitando as
   dependências e revisando a confirmação final do Cargo em cada publicação.
3. Revogar o token manual após o bootstrap. Não manter o token em GitHub Secrets.
4. Configurar Trusted Publishing separadamente para cada crate e para os
   valores exatos de proprietário/repositório, arquivo de workflow e ambiente.

Não executar nenhum passo de bootstrap até que as decisões do mantenedor sejam
aprovadas. Publicações no crates.io não podem ser apagadas; yank não remove o
código nem a versão.

## Workflow futuro

O workflow de publicação deve ser manual (`workflow_dispatch`), ter
`permissions` mínimas (`contents: read` e `id-token: write`) e usar um ambiente
protegido, por exemplo `crates-io-production`, com aprovação manual obrigatória
antes de cada release. Os jobs devem ser encadeados por dependência, não
executados em paralelo:

```text
publish-core -> publish-cpu -> publish-simd
```

Fixar todas as GitHub Actions em SHA completo, inclusive autenticação:

| Action | Referência fixada verificada |
|---|---|
| `actions/checkout` | `1af3b93b6815bc44a9784bd300feb67ff0d1eeb3` |
| `dtolnay/rust-toolchain` | `d915a31d3cb64096b97269d1c7dd6373c82e7d31` |
| `rust-lang/crates-io-auth-action` | `3268eb413133e2960fa4ae0e963ca76380c54cd9` |

O `rust-lang/crates-io-auth-action` fornece a saída `token` como credencial
temporária e revoga-a no fim do job. O workflow futuro deve passar essa saída
somente ao passo `cargo publish` que precisa dela; nunca imprimir, persistir ou
salvar o token como secret. A documentação consultada informa validade curta
(30 minutos).

Antes de ativar esse workflow, verificar novamente a documentação oficial,
as SHAs e os requisitos de Trusted Publishing. O workflow de CI existente ainda
usa tags de action móveis; esta auditoria não o converteu em workflow de
publicação nem alterou a política de publicação.

## Referências

- [Trusted Publishing — crates.io](https://crates.io/docs/trusted-publishing)
- [Cargo: Publishing a Crate](https://doc.rust-lang.org/cargo/reference/publishing.html)
- [crates-io-auth-action](https://github.com/rust-lang/crates-io-auth-action)

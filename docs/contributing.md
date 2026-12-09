# Contributing

## Set up

Follow [Install](getting-started/install.md). Before each commit, run:

```sh
make format
make test
make docs        # strict build: a broken link or snippet stops it
```

## Docstrings

The [API reference](reference/index.md) comes from docstrings, so each public name needs
one. Use the Mojo docstring format:

```mojo
def matmul_nt[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a @ b.T` for 2D `a` [m, k] and `b` [n, k], without copying `b.T`.

    Longer description, if necessary.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
```

- The first line is a summary of one sentence.
- Each module starts with a docstring.
- Give internal names a leading underscore. Then they need no docstring and they are not in
  the reference.

The documentation build checks the docstrings:

```sh
uv run mojo doc --diagnose-missing-doc-strings -Werror -o build/ember.json ember
```

## Code in the guides

Code examples in the guides come from files in `docs/snippets/`, with
`--8<-- "docs/snippets/file.mojo:section"`. The documentation build compiles and runs each
file. Thus an example that does not compile stops the build. Mark a section in the file with
`# --8<-- [start:section]` and `# --8<-- [end:section]`.

## Writing style

The documentation uses a style based on ASD-STE100 Simplified Technical English [^ste]. This
makes the text easy to read for readers whose first language is not English, and easy to
translate.

- Write sentences of 25 words or fewer. Put one instruction in each sentence.
- Use the active voice and simple tenses.
- Do not use phrasal verbs. Use a verb, not a noun made from a verb.
- Use one name for one thing. For example, always "worker", not "worker" and "thread" for
  the same thing.
- Write paragraphs of six sentences or fewer.
- Keep code names, numbers and units exact.

## Documentation site

```sh
make docs-serve   # http://127.0.0.1:8000, rebuilds when a file changes
```

A push to `master` builds the site and publishes it on GitHub Pages. The workflow is
`.github/workflows/docs.yml`.

[^ste]: ASD-STE100, *Simplified Technical English*, ASD. <https://www.asd-ste100.org/>

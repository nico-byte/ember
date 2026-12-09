# Tuning

The matmul kernel selects its parameters itself. For experiments, three build-time
defines replace the automatic values. Give them to `mojo run` or `mojo build` with `-D`:

```sh
uv run mojo run -I . -D EMBER_WORKERS=8 -D EMBER_KC=256 my_program.mojo
```

| Define          | Replaces                                  | Default                                        |
| --------------- | ----------------------------------------- | ---------------------------------------------- |
| `EMBER_WORKERS` | The number of threads for each matmul.    | An estimate from the size, up to all logical CPUs. |
| `EMBER_KC`      | The K block depth `kc`.                   | From the L1d size and associativity.           |
| `EMBER_MC`      | The row block height `mc`.                | From the L2 size and associativity.            |

The values are compile-time constants. They apply to all matmuls in the program.

## Recommendations

- Use the defaults first. Change one value at a time, and measure with `make bench`.
- `EMBER_WORKERS` set to the number of physical cores can help when other programs use the
  hyperthreads.
- A `kc` that is too large moves the B panel out of L1. The speed then falls quickly.

The [matmul design page](matmul-design.md) explains what each value controls.

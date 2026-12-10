"""GPU kernels. They compile only where Mojo finds a GPU; callers check
`has_accelerator()` at compile time before they use them."""

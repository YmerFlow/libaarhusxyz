# `df_apply` crashes on pandas 3 when the diff's dtype is wider than the column

`df_apply` ends each column with `df.loc[rows, dstcol] = values`, where `values`
is whatever dtype the externally-supplied `diffdf` happens to carry — typically
`int64`, because a hand-built DataFrame defaults to it (the `np.where` branches
also promote to `int64`). The destination columns use the library's own dtypes,
which are deliberately narrow — e.g. the in-use mask is `int8` (see
`transforms.py`, `(~np.isnan(gate)).astype(np.int8)`). pandas 2 silently
down-cast the wide diff into the narrow column; pandas 3 raises
`LossySetitemError` (surfacing as `TypeError`) and refuses on dtype width alone,
even though the diff's values fit the column losslessly.

**Fix:** the destination column's dtype is authoritative, so coerce each diff
column to it before assigning — an externally created frame with a wider dtype
than the library uses should be narrowed to match, not rejected. Before the
assignment, `values.astype(dst_dtype)` when the value set actually fits the
column: guard with `np.can_cast(values.dtype, dst_dtype, casting="safe")` or a
value-aware range check (`np.can_cast(..., "safe")` reports `False` for
`int64`→`int8` even when every value is in range). The assignment then becomes
same-dtype and pandas 3 accepts it; the float / NaN-dummy data path is unchanged
because there `values` already matches the column. Add a unit test that applies
an `int64` diff into an `int8` column under pandas 3 (fails before, passes after).

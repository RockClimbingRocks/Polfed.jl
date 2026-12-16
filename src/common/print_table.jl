"""
    print_table(io, f::Formatter, header, rows) -> Nothing

Print `rows` under `header` as a right-aligned text table with rounded Unicode borders. The
header is bold when `f.color` is `true`. The table is never cropped to the display width.

# Arguments
- `io::IO`: the sink.
- `f::Formatter`: the color switch.
- `header::AbstractVector{<:AbstractString}`: one label per column.
- `rows::AbstractMatrix{<:AbstractString}`: the preformatted cells, one table row per matrix row.

# Notes
Throws a `DimensionMismatch` if `rows` and `header` disagree on the number of columns.
"""
function print_table(io::IO, f::Formatter, header::AbstractVector{<:AbstractString},
                     rows::AbstractMatrix{<:AbstractString})
    ncols = length(header)
    size(rows, 2) == ncols ||
        throw(DimensionMismatch("table has $(size(rows, 2)) columns but $ncols header labels"))

    widths = [maximum(textwidth, view(rows, :, j); init = textwidth(header[j])) for j in 1:ncols]
    # Pad before styling: the ANSI codes must not count towards the column width.
    pad(cell, j) = " "^(widths[j] - textwidth(cell)) * cell
    rule(left, mid, right) = println(io, left, join(("─"^(w + 2) for w in widths), mid), right)

    rule("╭", "┬", "╮")
    println(io, "│ ", join((bold(f, pad(header[j], j)) for j in 1:ncols), " │ "), " │")
    rule("├", "┼", "┤")
    for i in axes(rows, 1)
        println(io, "│ ", join((pad(rows[i, j], j) for j in 1:ncols), " │ "), " │")
    end
    rule("╰", "┴", "╯")
    return nothing
end

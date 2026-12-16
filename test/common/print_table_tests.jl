using Test
using Polfed.Common: Formatter, print_table

@testset "print_table" begin
    table(header, rows; color = false) = sprint(io -> print_table(io, Formatter(color), header, rows))

    @testset "layout: right-aligned, width set by the widest of header and cells" begin
        @test table(["a", "long"], ["123" "x"; "4" "yz"]) == """
            ╭─────┬──────╮
            │   a │ long │
            ├─────┼──────┤
            │ 123 │    x │
            │   4 │   yz │
            ╰─────┴──────╯
            """
    end

    @testset "every line has the same display width, non-ASCII cells included" begin
        lines = split(chomp(table(["λ", "‖r‖"], ["漢字" "1"; "é" "22222"])), '\n')
        @test allequal(textwidth.(lines))
    end

    @testset "color only adds ANSI codes" begin
        header, rows = ["a", "long"], ["123" "x"; "4" "yz"]
        colored = table(header, rows; color = true)
        @test occursin("\e[1m", colored)
        @test replace(colored, r"\e\[[0-9;]*m" => "") == table(header, rows)
    end

    @testset "no rows" begin
        @test count('\n', table(["a", "b"], Matrix{String}(undef, 0, 2))) == 4
    end

    @testset "column count mismatch throws" begin
        @test_throws DimensionMismatch table(["a"], ["1" "2"])
    end
end

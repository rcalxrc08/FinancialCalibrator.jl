# Market data of the CBOE delayed quotes, on a synthetic option chain in the format of the CBOE: no network and no
# market data in the tests (a real chain is megabytes; test/local/cboe_spx.jl uses one when it is on disk).
using Test
using Dates
using JSON
using FinancialCalibrator
using FinancialMonteCarlo
using FinancialToolbox

const FC = FinancialCalibrator

# A chain of the SPX root on 12 November 2026, from Black and Scholes with a skew: the implied volatility of strike K at
# maturity T is skew_vol(K, T), every price is quoted with a bid and an ask 1% around it, so the mid is the price and
# put–call parity holds exactly. Each expiry lists its own strikes (#25): the short ones from 4500 to 5600 every 50, the
# others from 3000 to 7500 every 100.
const S0, RATE, DIVIDEND = 5000.0, 0.04, 0.01
skew_vol(K, T) = 0.2 - 0.15 * log(K / S0) / sqrt(1 + T)
listed_strikes(expiry) = expiry < Date(2027, 6, 1) ? (4500.0:50.0:5600.0) : (3000.0:100.0:7500.0)
function synthetic_chain(; expiries = Date.(["2026-11-20", "2026-12-18", "2027-03-19", "2027-06-17", "2027-12-17", "2028-12-15"]), strikes = listed_strikes)
    options = Dict{String, Any}[]
    for expiry in expiries, K in strikes(expiry), isCall in (true, false)
        T = Dates.value(expiry - Date(2026, 11, 12)) / 365
        σ = skew_vol(K, T)
        price = blsprice(S0, K, RATE, T, σ, DIVIDEND, isCall)
        symbol = "SPX" * Dates.format(expiry, "yymmdd") * (isCall ? "C" : "P") * lpad(round(Int, 1000 * K), 8, '0')
        push!(options, Dict("option" => symbol, "bid" => 0.99 * price, "ask" => 1.01 * price, "iv" => σ))
    end
    # a weekly option, a contract with no bid and one with a meaningless volatility: all left out
    push!(options, Dict("option" => "SPXW261124C05000000", "bid" => 50.0, "ask" => 51.0, "iv" => 0.2))
    push!(options, Dict("option" => "SPX271217C09000000", "bid" => 0.0, "ask" => 0.05, "iv" => 0.3))
    push!(options, Dict("option" => "SPX271217P01000000", "bid" => 0.05, "ask" => 0.1, "iv" => 6.3))
    return Dict("timestamp" => "2026-11-12 18:45:33", "data" => Dict("current_price" => S0, "options" => options))
end

@testset "CBOE delayed quotes" begin
    @test FC.parse_occ("SPX261218C05000000") == (root = "SPX", expiry = Date(2026, 12, 18), isCall = true, strike = 5000.0)
    @test FC.parse_occ("SPXW261124P07125500").strike == 7125.5
    @test_throws ArgumentError FC.parse_occ("SPX 261218C05000000")

    # the parity forward is the median over the strikes nearest to the spot (#29): an odd and an even number of them, and
    # nothing with fewer than two strikes quoted on both sides
    parity_quotes(K, F) = vcat([(strike = k, mid = max(f - k, 0) + 1, isCall = true) for (k, f) in zip(K, F)], [(strike = k, mid = max(k - f, 0) + 1, isCall = false) for (k, f) in zip(K, F)])
    @test FC.parity_forward(parity_quotes([90.0, 100.0, 110.0], [101.0, 99.0, 104.0]), 100.0, 0.0, 1.0) == 101.0
    @test FC.parity_forward(parity_quotes([90.0, 100.0, 110.0, 120.0], [101.0, 99.0, 104.0, 98.0]), 100.0, 0.0, 1.0) == 100.0
    @test FC.parity_forward(parity_quotes([100.0], [101.0]), 100.0, 0.0, 1.0) === nothing

    dir = mktempdir()
    write(FC.cboe_file("SPX", "12Nov2026", dir), JSON.json(synthetic_chain()))
    id = CalibrationID("SPX", "12Nov2026", "USD")
    raw = retriever(id, CboeInputStrategy(rate = RATE, dir = dir))
    @test raw isa RawMarketData
    @test raw.refDate == Date(2026, 11, 12)
    (; und, rate, surface, vols, dates) = adapter(raw)
    by_maturity(values, K) = (last_of = cumsum(length.(K)); [values[(last_of[i]-length(K[i])+1):last_of[i]] for i in eachindex(K)])
    at_maturities(curve, T) = [FinancialMonteCarlo.integral(curve, t) / t for t in T]
    @test und.S0 == S0
    # the adapter keeps the maturities between 0.1 and 5 years: four of the six expiries
    @test dates == Date.(["2027-03-19", "2027-06-17", "2027-12-17", "2028-12-15"])
    # every expiry keeps its listed strikes within the moneyness range, 0.8 to 1.2 (#25): nothing is interpolated
    @test surface.K[1] ≈ 4500.0:50.0:5600.0
    @test all(K ≈ 4000.0:100.0:6000.0 for K in surface.K[2:end])
    @test all(at_maturities(rate.r, surface.T) .≈ RATE)
    # put–call parity on the mid prices recovers the forward, and the dividend yield
    @test all(at_maturities(und.d, surface.T) .≈ DIVIDEND)
    # the times are ACT/365, as the quotes (#28): the forward rebuilt from the adapted rate and dividend curves is the
    # parity forward of the chain
    @test raw.basis == 3
    @test surface.T ≈ [yearfrac(Date(2026, 11, 12), d, 3) for d in dates]
    rebuilt = [S0 * exp(FinancialMonteCarlo.integral(rate.r, t) - FinancialMonteCarlo.integral(und.d, t)) for t in surface.T]
    @test rebuilt ≈ [S0 * exp((RATE - DIVIDEND) * Dates.value(d - Date(2026, 11, 12)) / 365) for d in dates] rtol = 1e-12
    # the volatilities of the CBOE at the listed strikes: the skew itself, out of the money puts below the forward and calls
    # above it giving the same volatility
    @test all(v ≈ skew_vol.(K, T) for (v, K, T) in zip(by_maturity(vols, surface.K), surface.K, surface.T))
    @test all(surface.isCall[i] == (surface.K[i] .>= rebuilt[i]) for i in eachindex(rebuilt))
    # another range, or the extremes of a grid (the moneyness of the strategies before #25)
    narrow = adapter(retriever(id, CboeInputStrategy(moneyness = (0.9, 1.1), dir = dir)))
    @test length.(narrow.surface.K) == [21, 11, 11, 11]
    @test CboeInputStrategy(moneyness = 0.9:0.05:1.1).moneyness == (0.9, 1.1)
    @test_throws ArgumentError CboeInputStrategy(moneyness = (0.0, 1.1))
    # a root that is not in the chain; a range with no listed strike
    @test_throws ArgumentError retriever(id, CboeInputStrategy(root = "SPXW", dir = dir))
    @test_throws ArgumentError retriever(id, CboeInputStrategy(moneyness = (2.0, 3.0), dir = dir))
    # the strategy that downloads the current chain (not called: no network in the tests)
    web = CboeWebInputStrategy(rate = 0.03, dir = "chains")
    @test web.rate == 0.03 && web.index && web.dir == "chains" && web.root === nothing
    @test CboeWebInputStrategy().dir === nothing
    @test FC.cboe_file("SPX", "12Nov2026", "chains") == joinpath("chains", "CboeOptions_SPX12Nov2026.json")
end

# The adapter selects the volatilities of the maturities it keeps (#2): a maturity below the lower threshold, first in
# the file, is dropped with its row.
@testset "Adapter with a maturity outside the thresholds" begin
    ref = "2020-01-01"
    spot = """[{"referenceDate":"$ref","value":100.0}]"""
    dates = ["2020-01-15", "2020-07-01", "2021-01-01", "2022-01-01", "2023-01-01"]
    curve = "[" * join(["""{"referenceDate":"$ref","maturityDate":"$d","value":0.01}""" for d in dates], ",") * "]"
    # the volatility of maturity i and moneyness m is i / 10 + m / 100
    vols = "[" * join(["""{"referenceDate":"$ref","maturityDate":"$d","pointValue":$m,"pointType":"MONEYNESS","value":$(i / 10 + m / 100)}""" for (i, d) in enumerate(dates) for m in (0.9, 1.0, 1.1)], ",") * "]"
    market = adapter(RawMarketData(Date(2020), spot, curve, curve, vols))
    @test market.dates == Date.(dates[2:end])
    @test market.vols ≈ [i / 10 + m / 100 for m in (0.9, 1.0, 1.1), i in 2:5][:]
    # a surface that is not a grid (#25): every maturity keeps the moneyness points it is quoted at, in any order, and
    # one left without a point within the thresholds (0.7 to 2) is dropped
    moneyness = Dict(dates[2] => (1.1, 0.9), dates[3] => (0.8, 0.9, 1.0, 1.2, 1.5), dates[4] => (2.5,), dates[5] => (0.5, 1.0))
    ragged = "[" * join(["""{"referenceDate":"$ref","maturityDate":"$d","pointValue":$m,"pointType":"MONEYNESS","value":$(i / 10 + m / 100)}""" for (i, d) in enumerate(dates) for m in get(moneyness, d, ())], ",") * "]"
    market = adapter(RawMarketData(Date(2020), spot, curve, curve, ragged))
    @test market.dates == Date.(dates[[2, 3, 5]])
    @test collect.(market.surface.K) ≈ [[90.0, 110.0], [80.0, 90.0, 100.0, 120.0, 150.0], [100.0]]
    @test market.vols ≈ [0.209, 0.211, 0.308, 0.309, 0.31, 0.312, 0.315, 0.51]
    @test [FinancialMonteCarlo.integral(market.rate.r, t) / t for t in market.surface.T] ≈ fill(0.01, 3)
end

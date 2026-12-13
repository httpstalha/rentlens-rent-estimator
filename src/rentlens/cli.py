"""Command-line interface: estimate, cities, evaluate."""

from __future__ import annotations

import argparse
import json
import math
import sys

from rentlens.data import Listing, area_tier_for, generate_listings
from rentlens.features import encode
from rentlens.metrics import mae, mape, median_ape, r2, rmse
from rentlens.model import RidgeRegressor
from rentlens.service import RentEstimator, city_summaries


def _add_listing_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--city", required=True)
    parser.add_argument("--area", help="named area, e.g. 'Johar Town' (tier is looked up)")
    parser.add_argument("--tier", choices=["premium", "mid", "budget"], default="mid")
    parser.add_argument("--type", dest="property_type",
                        choices=["apartment", "house", "portion"], default="apartment")
    parser.add_argument("--sqft", type=float, required=True)
    parser.add_argument("--bedrooms", type=int, required=True)
    parser.add_argument("--bathrooms", type=int, default=2)
    parser.add_argument("--floor", type=int, default=0)
    parser.add_argument("--age-years", type=float, default=5.0)
    parser.add_argument("--distance-km", type=float, default=5.0)
    parser.add_argument("--furnished", action="store_true")
    parser.add_argument("--parking", action="store_true")
    parser.add_argument("--lift", action="store_true")
    parser.add_argument("--generator-backup", action="store_true")
    parser.add_argument("--no-gas", action="store_true")
    parser.add_argument("--asking-rent", type=float)
    parser.add_argument("--json", action="store_true", help="print JSON instead of text")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rentlens", description="Fair-rent estimator for Pakistani cities")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_listing_args(sub.add_parser("estimate", help="estimate one property"))
    sub.add_parser("cities", help="list supported cities and areas")
    ev = sub.add_parser("evaluate", help="train/test evaluation on synthetic listings")
    ev.add_argument("--json", action="store_true")
    return parser


def _cmd_estimate(args: argparse.Namespace) -> int:
    tier = args.tier
    if args.area:
        found = area_tier_for(args.city, args.area)
        if found is None:
            print(f"warning: area {args.area!r} not known for {args.city}; using --tier {tier}",
                  file=sys.stderr)
        else:
            tier = found
    listing = Listing(
        city=args.city, area_tier=tier, property_type=args.property_type,
        area_sqft=args.sqft, bedrooms=args.bedrooms, bathrooms=args.bathrooms,
        floor=args.floor, age_years=args.age_years, furnished=args.furnished,
        parking=args.parking, lift=args.lift, generator_backup=args.generator_backup,
        gas_available=not args.no_gas, distance_center_km=args.distance_km,
    )
    try:
        result = RentEstimator().estimate(listing, args.asking_rent)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0
    print(f"Estimated fair rent: {result.currency} {result.estimated_rent:,}/month")
    print(f"Likely range:        {result.currency} {result.range_low:,} – {result.range_high:,}")
    print(f"Rent per sq ft:      {result.currency} {result.rent_per_sqft}")
    if result.verdict:
        print(f"Asking rent:         {result.currency} {result.asking_rent:,} "
              f"({result.asking_vs_estimate_pct:+.1f}% vs estimate) -> {result.verdict.upper()}")
        print(f"Negotiation target:  {result.currency} {result.negotiation_target:,}")
    print("Top factors vs an average listing:")
    for factor in result.top_factors:
        print(f"  {factor.name}: {factor.effect_pct:+.1f}%")
    return 0


def evaluate(seed: int = 7) -> dict:
    """Hold-out evaluation: train on one seed, test on unseen listings."""
    train = generate_listings(4000, seed=42)
    test = generate_listings(1000, seed=seed)
    model = RidgeRegressor(1.0).fit(
        [encode(l) for l, _ in train], [math.log(r) for _, r in train]
    )
    y_true = [rent for _, rent in test]
    y_pred = [math.exp(model.predict(encode(l))) for l, _ in test]
    return {
        "test_size": len(test),
        "mae_pkr": round(mae(y_true, y_pred)),
        "rmse_pkr": round(rmse(y_true, y_pred)),
        "r2": round(r2(y_true, y_pred), 4),
        "mape_pct": round(mape(y_true, y_pred) * 100, 2),
        "median_ape_pct": round(median_ape(y_true, y_pred) * 100, 2),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "estimate":
        return _cmd_estimate(args)
    if args.command == "cities":
        for row in city_summaries(RentEstimator()):
            areas = "; ".join(f"{tier}: {', '.join(names)}" for tier, names in row["areas"].items())
            print(f"{row['city']}: median {row['median_listing_rent']:,} PKR — {areas}")
        return 0
    if args.command == "evaluate":
        result = evaluate()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            for key, value in result.items():
                print(f"{key}: {value}")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

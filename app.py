"""Streamlit UI for RentLens. Run: streamlit run app.py"""

import streamlit as st

from rentlens.data import CITY_PROFILES, Listing
from rentlens.service import RentEstimator


@st.cache_resource
def get_estimator() -> RentEstimator:
    return RentEstimator()


st.set_page_config(page_title="RentLens — Fair Rent Estimator", layout="centered")
st.title("RentLens — Fair Rent Estimator")
st.caption("Estimate a fair monthly rent in Pakistani cities and check an asking rent before you negotiate.")

estimator = get_estimator()
col1, col2 = st.columns(2)
with col1:
    city = st.selectbox("City", sorted(CITY_PROFILES))
    areas = CITY_PROFILES[city]["areas"]
    area = st.selectbox("Area", [name for names in areas.values() for name in names])
    tier = next(t for t, names in areas.items() if area in names)
    property_type = st.selectbox("Property type", ["apartment", "house", "portion"])
    area_sqft = st.number_input("Covered area (sq ft)", 200, 20000, 1100, step=50)
with col2:
    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    bathrooms = st.number_input("Bathrooms", 1, 10, 2)
    floor = st.number_input("Floor (0 = ground)", 0, 40, 1)
    age_years = st.number_input("Building age (years)", 0.0, 80.0, 5.0)
    distance = st.number_input("Distance from city centre (km)", 0.0, 60.0, 5.0)

c1, c2, c3, c4, c5 = st.columns(5)
furnished = c1.checkbox("Furnished")
parking = c2.checkbox("Parking")
lift = c3.checkbox("Lift")
generator = c4.checkbox("Generator backup")
gas = c5.checkbox("Gas connection", value=True)
asking = st.number_input("Asking rent (PKR, 0 = not sure)", 0, 2_000_000, 0, step=1000)

if st.button("Estimate fair rent", type="primary"):
    listing = Listing(
        city=city, area_tier=tier, property_type=property_type,
        area_sqft=float(area_sqft), bedrooms=int(bedrooms), bathrooms=int(bathrooms),
        floor=int(floor), age_years=float(age_years), furnished=furnished,
        parking=parking, lift=lift, generator_backup=generator,
        gas_available=gas, distance_center_km=float(distance),
    )
    est = estimator.estimate(listing, asking or None)
    st.metric("Estimated fair rent", f"PKR {est.estimated_rent:,}/month",
              f"range {est.range_low:,} – {est.range_high:,}")
    st.write(f"Rent per sq ft: **PKR {est.rent_per_sqft}** · "
             f"Median listing in {city}: **PKR {int(estimator.city_median_rent(city)):,}**")
    if est.verdict:
        st.write(f"Asking rent is **{est.asking_vs_estimate_pct:+.1f}%** vs the estimate "
                 f"→ **{est.verdict.upper()}**. Negotiation target: "
                 f"**PKR {est.negotiation_target:,}**.")
    st.subheader("Top factors vs an average listing")
    for factor in est.top_factors:
        st.write(f"- {factor.name}: {factor.effect_pct:+.1f}%")

"""Enums (Mode, Purpose), Polars/GeoPandas schemas and the results stage names shared across all modules."""

from enum import StrEnum

import polars as pl


class Mode(StrEnum):
    """Travel modes used as categorical values in journey legs."""

    OTHER = "mode_other"
    UNKNOWN = "mode_unknown"
    BOAT = "mode_boat"
    BUS = "mode_bus"
    COACH = "mode_coach"
    WALK = "mode_walk"
    CYCLE = "mode_cycle"
    MOTORCYCLE = "mode_motorcycle"
    TAXI = "mode_taxi"
    TRAIN = "mode_train"
    TRAMWAY = "mode_tramway"
    VEH_PASS = "mode_vehicle_passenger"
    CAR = "mode_car"


class Purpose(StrEnum):
    """Trip purposes used as categorical values in journey departure/arrival records."""

    OTHER = "purp_other"
    UNKNOWN = "purp_unknown"
    HOME = "purp_home"
    WORK_MAIN = "purp_work"
    WORK_OTHER = "purp_work_other"
    STUDY = "purp_study"
    VISIT = "purp_visit"
    ESCORT = "purp_escort"
    PERSONAL = "purp_personal"
    SHOP = "purp_shopping"
    ENTERTAINMENT = "purp_entertainment"
    LEISURE_OTHER = "purp_leisure_other"
    LONG_DISTANCE_TRIP = "purp_long_distance_trip"


LOCATIONS_SCHEMA = {
    "loc_id": "object",
    "loc_name": "object",
    "type": "object",
    "lon": "float64",
    "lat": "float64",
    "geometry": "geometry",
}
LOCATIONS_COLUMNS = list(LOCATIONS_SCHEMA.keys())

USER_JOURNEY_SCHEMA = pl.Schema({
    "user_id": pl.String,
    "journey_id": pl.String,
    "leg_id": pl.Int8,
    "leg_mode": pl.Categorical(),
    "leg_line": pl.String,
    "duration": pl.Duration(),
    "dep_day": pl.Date,
    "dep_time": pl.Time,
    "dep_purpose": pl.Categorical(),
    "dep_loc_id": pl.String,
    "arr_loc_id": pl.String,
    "arr_purpose": pl.Categorical(),
})

USER_SCHEMA = pl.Schema({
    "user_id": pl.String,
    "hh_id": pl.String,
    "home_loc_id": pl.String,
    "hh_num_adults": pl.UInt32,
    "hh_num_children": pl.UInt32,
    "hh_num_vehicles": pl.String,
    "income_quartile": pl.String,
    "age_band": pl.String,
    "employment_status": pl.String,
    "student_status": pl.String,
    "can_drive": pl.Boolean,
    "has_transit_pass": pl.Boolean,
    "work_loc_id": pl.String,
    "study_loc_id": pl.String,
    "work_status": pl.String,
    "study_status": pl.String,
    "hh_num_workers": pl.UInt32,
    "hh_num_students": pl.UInt32,
    "household_work_loc_ids": pl.List(pl.String),
    "household_study_loc_ids": pl.List(pl.String),
})

ANCHOR_LOCATIONS_SCHEMA = pl.Schema({
    "user_id": pl.String,
    "kind": pl.String,
    "loc_id": pl.String,
})

EDGE_LIST_SCHEMA = pl.Schema({
    "orig_loc_id": pl.String,
    "dest_loc_id": pl.String,
    "travel_time_min": pl.Float64,
})

WALK_EDGE_LIST_SCHEMA = EDGE_LIST_SCHEMA
LINK_EDGE_LIST_SCHEMA = EDGE_LIST_SCHEMA

CRS = "EPSG:4326"

PER_USER_STAGE = "test_user"
SCORE_VECTOR_STAGE = "test_scores"
HOME_DISTANCE_STAGE = "test_distances"
FITTED_PARAM_STAGE = "fitted_params"

HOUSEHOLD_COLUMN = "group_id"
"""Per-user results column holding the household group id of each test user."""

HOUSEHOLD_VISITS_SUFFIX = "hhvis"
"""Name suffix of a variant given the visits of the earlier members of each user's household."""

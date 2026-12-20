"""Stable feature-schema names shared by training and inference."""

from __future__ import annotations

from jellyfy_sr.domain.recommendation import FEATURE_SCHEMA_VERSION
from jellyfy_sr.features.vector import FeatureVector

# Names emitted by FeatureBuilder. Changing this list requires a schema bump.
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "user.totalPlays",
    "user.uniqueTracks",
    "user.uniqueArtists",
    "user.uniqueAlbums",
    "user.favoriteTracks",
    "user.favoriteArtists",
    "user.activeDays",
    "user.accountAgeDays",
    "user.activityRate",
    "user.tasteStrength",
    "track.globalPlayCount",
    "track.uniqueUsers",
    "track.favoriteCount",
    "track.plays7d",
    "track.plays30d",
    "track.plays90d",
    "track.ageDays",
    "track.durationMs",
    "track.year",
    "track.artistPopularity",
    "track.albumPopularity",
    "userTrack.playCount",
    "userTrack.totalPlayMs",
    "userTrack.completionRate",
    "userTrack.skipRate",
    "userTrack.favorite",
    "userTrack.lastPlayedAt",
    "userTrack.daysSinceLastPlay",
    "userTrack.recentPlayCount",
    "userArtist.playCount",
    "userArtist.uniqueTracksPlayed",
    "userArtist.totalPlayMs",
    "userArtist.completionRate",
    "userArtist.skipRate",
    "userArtist.favorite",
    "userArtist.lastPlayedAt",
    "userArtist.daysSinceLastPlay",
    "userArtist.affinity",
    "audioSimilarity",
    "audioTempoSimilarity",
    "audioEnergySimilarity",
    "audioDanceabilitySimilarity",
    "audioValenceSimilarity",
    "audioTimbreSimilarity",
    "audioInstrumentationSimilarity",
    "metadataSimilarity",
    "artistSimilarity",
    "albumSimilarity",
    "trackCFSimilarity",
    "artistCFSimilarity",
    "userCFSimilarity",
    "longTermTasteSimilarity",
    "recentTasteSimilarity",
    "sessionSimilarity",
    "previousTrackSimilarity",
    "artistContinuity",
    "genreContinuity",
    "energyContinuity",
    "sessionPosition",
    "sessionDuration",
    "tracksPlayedThisSession",
    "recentSessionSkipRate",
    "recentSessionCompletionRate",
    "hourOfDay",
    "hourBucket",
    "dayOfWeek",
    "isWeekend",
    "recommendationType",
    "sessionLength",
    "queuePosition",
    "novelty",
    "userExposure",
    "artistExposure",
    "albumExposure",
    "daysSinceLastExposure",
    "uncertainty",
    "explorationValue",
    "sourceCount",
    "fromPersonal",
    "fromCF",
    "fromArtist",
    "fromMetadata",
    "fromAudio",
    "fromTaste",
    "fromSession",
    "fromExploration",
    "bestGeneratorRank",
    "averageGeneratorPercentile",
    "generatorAgreement",
)

IMPRESSION_FEATURE_NAMES: tuple[str, ...] = (
    "impression.position",
    "impression.exposureLevel",
    "baselineScore",
)

AUX_PREDICTION_NAMES: tuple[str, ...] = ("pPlay", "pSkip", "pPreference")


def _with_availability(names: tuple[str, ...]) -> tuple[str, ...]:
    columns: list[str] = []
    for name in names:
        columns.append(name)
        columns.append(f"avail.{name}")
    return tuple(columns)


AUX_FEATURE_NAMES: tuple[str, ...] = _with_availability(BASE_FEATURE_NAMES + IMPRESSION_FEATURE_NAMES)
RANKER_FEATURE_NAMES: tuple[str, ...] = _with_availability(
    BASE_FEATURE_NAMES + IMPRESSION_FEATURE_NAMES + AUX_PREDICTION_NAMES
)


def encode_base(
    features: FeatureVector,
    *,
    baseline_score: float,
    position: float = 0.0,
    exposure_level: float = 0.0,
    position_available: bool = False,
    exposure_available: bool = False,
) -> dict[str, float]:
    """Flatten a FeatureVector plus impression/baseline extras (no auxiliary preds)."""
    row: dict[str, float] = {}
    for name in BASE_FEATURE_NAMES:
        row[name] = features.get(name, 0.0)
        row[f"avail.{name}"] = 1.0 if features.is_available(name) else 0.0
    row["impression.position"] = float(position)
    row["avail.impression.position"] = 1.0 if position_available else 0.0
    row["impression.exposureLevel"] = float(exposure_level)
    row["avail.impression.exposureLevel"] = 1.0 if exposure_available else 0.0
    row["baselineScore"] = float(baseline_score)
    row["avail.baselineScore"] = 1.0
    return row


def encode_ranker(
    base_row: dict[str, float],
    *,
    p_play: float,
    p_skip: float,
    p_preference: float,
    aux_available: bool = True,
) -> dict[str, float]:
    row = dict(base_row)
    flag = 1.0 if aux_available else 0.0
    row["pPlay"] = float(p_play)
    row["pSkip"] = float(p_skip)
    row["pPreference"] = float(p_preference)
    row["avail.pPlay"] = flag
    row["avail.pSkip"] = flag
    row["avail.pPreference"] = flag
    return row


def schema_version() -> int:
    return FEATURE_SCHEMA_VERSION

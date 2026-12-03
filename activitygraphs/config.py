"""Hydra/OmegaConf dataclass config tree and ``read_config`` helper."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

# ===================================================
# Small sub-inputs
# ===================================================


@dataclass
class GTFSFeeds:
    """GTFS feeds of a dataset and corresponding service date from which to read timetable data.

    Attributes:
        service_date: An ISO date, a weekday within the survey start and end dates.
        feeds: Path to each GTFS, as a directory or a zip file, keyed by feed name.
    """

    service_date: str
    feeds: dict[str, str]


@dataclass
class OverturePaths:
    """File names for Overture Maps land-use and place data."""

    directory: str
    land_use: str
    place: str


@dataclass
class TPGBoundaryPaths:
    """File names for Geneva boundary shapefiles (subsectors, postcodes, boundaries)."""

    directory: str

    geneva_subsectors: str
    french_postcodes: str
    swiss_postcodes: str
    swiss_localities: str
    swiss_boundaries: str


@dataclass
class THATSBoundaryPaths:
    """File names for Toronto THATS boundary shapefiles (CMA, census tracts, dissemination areas)."""

    directory: str

    metropolitan_areas: str
    census_tracts: str
    dissemination_areas: str


@dataclass
class CMAPBoundaryPaths:
    """File names for CMAP MyDailyTravel boundary shapefiles (census tracts)."""

    directory: str
    census_tracts: str


@dataclass
class TTSBoundaryPaths:
    """Boundary files of the TTS traffic zones, of the census dissemination areas and of the census tracts."""

    directory: str
    zones: str
    dissemination_areas: str
    census_tracts: str


@dataclass
class StatsPaths:
    """Base class for census statistics file config."""

    directory: str


@dataclass
class TPGStatsPaths(StatsPaths):
    """Census statistics file config for Geneva (square grid of job and population data)."""

    file: str


@dataclass
class THATSStatsPaths(StatsPaths):
    """Census statistics file config for THATS (separate population and jobs CSVs)."""

    population: str
    jobs: str


@dataclass
class CMAPStatsPaths(StatsPaths):
    """Census statistics file config for CMAP MyDailyTravel survey."""

    population: str
    jobs: str


@dataclass
class TTSStatsPaths(StatsPaths):
    """Census statistics file config for one TTS survey version.

    Attributes:
        population: The census profile CSV with the population of each dissemination area.
        jobs: The census CSV with the workers of each census tract of work.
        jobs_census_year: The census year of ``jobs``, 2016 or 2021. The year picks the reader of the file.
    """

    population: str
    jobs: str
    jobs_census_year: int


# ===================================================
# Dataset-specific input
# ===================================================


@dataclass
class SurveyPaths:
    """Base class for dataset raw-file inputs."""

    raw_journeys: str
    overture: OverturePaths


@dataclass
class PTPaths(SurveyPaths):
    """Base class for the raw-file inputs of a dataset with public transport feeds and an OSM extract.

    Attributes:
        gtfs: The GTFS feeds of the dataset and assoc. service date.
        osm_extract: File name of the OSM extract clipped to the zones, in ``paths.osm``.
        osm_clip_polygon: File name of the clip polygon of the OSM extract, in ``paths.osm``.
    """

    gtfs: GTFSFeeds
    osm_extract: str
    osm_clip_polygon: str


@dataclass
class TPGPaths(PTPaths):
    """Raw file paths for the TPG survey."""

    statistics: TPGStatsPaths
    boundaries: TPGBoundaryPaths


@dataclass
class THATSPaths(SurveyPaths):
    """Raw file inputs for the Toronto THATS survey."""

    statistics: THATSStatsPaths
    boundaries: THATSBoundaryPaths

    raw_person: str
    raw_household: str
    raw_activities: str


@dataclass
class CMAPPaths(PTPaths):
    """Raw file inputs for the CMAP MyDailyTravel survey."""

    statistics: CMAPStatsPaths
    boundaries: CMAPBoundaryPaths

    raw_person: str
    raw_household: str


@dataclass
class TTSPaths(PTPaths):
    """Raw file inputs for one survey version of the Transportation Tomorrow Survey."""

    statistics: TTSStatsPaths
    boundaries: TTSBoundaryPaths

    raw_person: str
    raw_household: str


# ===================================================
# Paths for datasets
# ===================================================


@dataclass
class DataPaths:
    """Filesystem paths for a dataset (raw, processed, external)."""

    processed: Path
    raw: Path

    external: Path
    gtfs: Path
    osm: Path


# ===================================================
# Data configs
# ===================================================


@dataclass
class DataConfig:
    """Base dataset configuration: name, survey loader key, inputs, paths, and the distance bands the region is split into."""

    name: str
    survey: str
    inputs: SurveyPaths
    paths: DataPaths
    distance_bands: list[float]
    train_batch_fraction: float
    max_epochs: int


@dataclass
class TPGDataConfig(DataConfig):
    """Dataset config for the TPG survey."""

    inputs: TPGPaths  # pyrefly: ignore[bad-override-mutable-attribute]


@dataclass
class THATSDataConfig(DataConfig):
    """Dataset config for the Toronto THATS survey."""

    inputs: THATSPaths  # pyrefly: ignore[bad-override-mutable-attribute]


@dataclass
class CMAPDataConfig(DataConfig):
    """Dataset config for the Chicago CMAP MyDailyTravel 2022 survey."""

    inputs: CMAPPaths  # pyrefly: ignore[bad-override-mutable-attribute]


@dataclass
class TTSDataConfig(DataConfig):
    """Dataset config for a TTS survey version, 2016 or 2022."""

    inputs: TTSPaths  # pyrefly: ignore[bad-override-mutable-attribute]
    survey_version: int


# ===================================================
# Overall config (outputs + main)
# ===================================================


@dataclass
class OutputPaths:
    """Filesystem paths for experiment outputs (reports, run directories, overfit run directories, figures)."""

    reports: Path
    runs: Path
    overfit: Path
    figures: Path


@dataclass
class LossConfig:
    """Loss configuration: type (BPR, BCE, softmax or multinomial) and associated params."""

    type: Literal["bce", "bpr", "softmax", "multinomial"] = "bce"
    n_pairs: int = 128
    neg_sampler: Literal["uniform", "hard", "rank"] = "uniform"
    is_near_threshold: int = 5
    rank_scale: float = 50.0
    uniform_share: float = 0.5


@dataclass
class TrainerConfig:
    """Keyword arguments of the Lightning ``Trainer`` of every learned model."""

    max_epochs: int
    accelerator: str
    gradient_clip_val: float
    fast_dev_run: bool
    overfit_batches: int
    limit_train_batches: float
    check_val_every_n_epoch: int
    enable_progress_bar: bool
    enable_model_summary: bool


@dataclass
class LoaderConfig:
    """DataLoader settings of every split."""

    batch_size: int
    num_workers: int


@dataclass
class LRSchedulerConfig:
    """Keyword arguments of the ``ReduceLROnPlateau`` scheduler."""

    factor: float
    patience: int


@dataclass
class EarlyStoppingConfig:
    """Early stopping on the loss's monitored validation metric.

    Attributes:
        patience: Number of epochs without improvement after which a model stops training. None trains every model
            for ``trainer.max_epochs``.
    """

    patience: int | None


@dataclass
class HomePEConfig:
    """Home-anchored positional encoding settings.

    Attributes:
        bins: Number of RBF centres, at least 2, which is the number of feature columns added.
        max_hops: Hop distance at which the encoding is capped, and the position of the last centre.
    """

    bins: int
    max_hops: int


@dataclass
class TrainConfig:
    """Training configuration for development and debugging.

    Attributes:
        train_fraction: Share of the training households kept for training, drawn with ``split_seed``. The validation
            and test splits are kept whole.
    """

    split_seed: int
    train_seeds: list[int]

    loader: LoaderConfig
    val_size: float
    test_size: float
    train_fraction: float

    overfit_lr: float | None
    overfit_epochs: int
    schedule_lr: bool
    lr_scheduler: LRSchedulerConfig
    early_stopping: EarlyStoppingConfig
    home_pe: HomePEConfig
    calibration_bins: int
    compile: bool
    debug: bool
    save_score_vectors: bool
    log_train_ranking: bool
    max_recall_k: int

    wandb: bool
    wandb_project: str
    wandb_entity: str | None

    loss: LossConfig


@dataclass
class VariantConfig:
    """Config for one variant in the variant list of an experiment.

    Attributes:
        model: Key of the architecture in ``cfg.models``.
        set: Model config fields overridden for this variant.
        features: Flags of ``InputFeatures`` overridden for this variant. A flag left out keeps its default.
        sweep: At most one model config field, mapped to the values it is trained at, one variant per value. Empty
            trains one variant.
    """

    model: str
    # Any: the value type depends on the key, and OmegaConf 2.3 rejects a union element type in a list.
    set: dict[str, Any] = field(default_factory=dict)
    features: dict[str, bool] = field(default_factory=dict)
    sweep: dict[str, list[Any]] = field(default_factory=dict)


VALID_SCALING_SOURCES = ("source", "target")
"""Valid sources for the scaling of the features transforms given to a restored variant,
the ``scalings`` of ``TransferConfig``."""


@dataclass
class TransferConfig:
    """Settings of 1) variants restored from the checkpoints of a recorded run, and 2) the baselines fit on the run dataset.

    Each restored variant is run once per scaling in ``scalings``, and fine-tuned again when ``fine_tune`` is on.

    Attributes:
        source_run: Id of the recorded run, ``{dataset}-{experiment}-{YYYYmmdd-HHMMSS}``. Variants are not restored if ``None``.
        variants: Names of the variants to be restored, as reported by the recorded run.
        scalings: The feature transforms applied to the inputs of each restored variant, each one of ``VALID_SCALING_SOURCES``.
            ``source`` reads the transforms fitted on the training split of the recorded run's dataset. ``target``
            reads the transforms of the dataset of this run. A recorded run of this run's dataset takes ``source``
            alone.
        test_restored: Test the restored variants as they were trained in the recorded run (without fine-tuning).
        fine_tune: Train each restored variant on the training split of this run, then test it.
        fine_tune_lr_scale: Factor applied to the learning rate of a fine-tuned restored variant.
        fit_baselines_on_source: Also fit the baselines on the dataset of the recorded run. Each one is then tested on
            this run's test users under its own name suffixed with ``-from{dataset}``. On a dataset with other nodes,
            only the baselines that hold no value per node are fitted: ``Uniform``, ``GlobalMarginal``,
            ``DistanceDecay`` and ``GravityJobsPop``.
        test_on_all_users: Test on every user of this run's dataset, the training and validation users included. The
            experiment then does not train variants, and every restored variant comes from another dataset and is only
            tested. The baselines fitted on this run's dataset are restricted to only ones that do not read visits,
            i.e. ``Uniform`` and ``DistanceDecay``.
    """

    source_run: str | None
    variants: list[str]
    scalings: list[str]
    test_restored: bool
    fine_tune: bool
    fine_tune_lr_scale: float
    fit_baselines_on_source: bool
    test_on_all_users: bool


@dataclass
class ExperimentConfig:
    """Config for the experiment to run, from the ``experiment`` config group.

    Attributes:
        name: Name of the experiment, which labels its W&B runs.
        variants: The variants trained by the experiment, in training order.
    """

    name: str
    variants: list[VariantConfig]


@dataclass
class ModelConfig:
    """Config for one architecture, from the ``model`` config group. Contains name, optimiser settings and model arch.

    Attributes:
        architecture: Key of the builder in ``models.architectures.BUILDERS`` that constructs the scorer.
        name: Name the architecture is reported under; a variant appends its flags to it.
        lr: Initial AdamW learning rate.
        weight_decay: AdamW weight decay.
        loss: Loss settings of this model, each replacing the same field of ``train.loss``. None trains the model with
            ``train.loss``.
    """

    architecture: str
    name: str
    lr: float
    weight_decay: float
    loss: LossConfig | None


@dataclass
class NetworkConfig(ModelConfig):
    """Config for an neural network architecture.

    Attributes:
        hidden_channels: Width of the hidden layers.
        dropout: Dropout probability.
    """

    hidden_channels: int
    dropout: float


@dataclass
class MLPConfig(NetworkConfig):
    """Config for the node-wise MLP (``NodeMLP``).

    Attributes:
        num_layers: Number of linear layers.
    """

    num_layers: int


@dataclass
class GATConfig(NetworkConfig):
    """Config for the GATv2 with skip connections (``GAT``).

    Attributes:
        num_pre_layers: Number of linear layers before message passing.
        num_gcn_layers: Number of message-passing layers.
        num_post_layers: Number of linear layers after message passing.
        residuals: Add residual connections around the message-passing layers.
        norm: Normalisation applied to each message-passing layer's input, or None for none.
    """

    num_pre_layers: int
    num_gcn_layers: int
    num_post_layers: int
    residuals: bool
    norm: Literal["layer_norm", "batch_norm"] | None


@dataclass
class ResMLPConfig(NetworkConfig):
    """Config for a more powerful node-wise network (``ResMLP``), i.e. a ``GAT`` with no edges.

    Attributes:
        num_pre_layers: Number of linear layers before the residual layers.
        num_res_layers: Number of residual layers, each the map of a message-passing layer of the ``GAT`` on a node
            with no edge.
        num_post_layers: Number of linear layers after the residual layers.
        residuals: Add residual connections around the residual layers.
        norm: Normalisation applied to each residual layer's input, or None for none.
    """

    num_pre_layers: int
    num_res_layers: int
    num_post_layers: int
    residuals: bool
    norm: Literal["layer_norm", "batch_norm"] | None


@dataclass
class GPSConfig(NetworkConfig):
    """Config for the GPS graph transformer (``GraphTransformer``).

    Attributes:
        num_layers: Number of GPS layers.
        num_heads: Number of attention heads per layer.
    """

    num_layers: int
    num_heads: int


@dataclass
class TwoTowerConfig(GATConfig):
    """Config for the two-tower scorer (``TwoTowerScorer``), whose node tower is a ``GAT`` with the fields of ``GATConfig``.

    Attributes:
        embedding_dim: Width ``d`` of the node and user embeddings.
        num_user_layers: Number of linear layers of the user tower.
        num_pair_layers: Number of linear layers of the pairwise block.
        bias: The bias of each node. ``location`` is a linear function of the node embedding. ``embedding_mlp`` is an
            MLP of the node embedding. ``feature_mlp`` is an MLP of the location features, through a city-specific
            projection to width ``d``. ``node`` is a free parameter per node, an in-city diagnostic.
        num_bias_layers: Number of linear layers of the ``embedding_mlp`` and ``feature_mlp`` biases.
        pair_location_features: Give the pairwise block the location features, through a city-specific projection
            to width ``d``.
        node_embedding: Append a learned embedding of each node's identity, of width ``d``, to the node tower's
            input. It is an in-city diagnostic.
    """

    embedding_dim: int
    num_user_layers: int
    num_pair_layers: int
    bias: Literal["location", "embedding_mlp", "feature_mlp", "node"]
    num_bias_layers: int
    pair_location_features: bool
    node_embedding: bool


@dataclass
class LogitConfig(ModelConfig):
    """Config for the destination choice logit (``DestinationLogit``).

    Attributes:
        specification: The terms of the utility and the user attributes crossed with them. ``full`` crosses every
            term with every user attribute. Its terms are the location features, the accessibility features, the
            Tanner terms of the distance from home, the travel times from home and the anchor terms, each kept by
            its input flag. ``simple`` crosses only the Tanner terms of the distance from home, and only with the
            attributes of ``distance_attributes``. Its other terms are the travel times from home and the anchor
            terms, each with one coefficient for every user. It has no location or accessibility feature. Both add
            the composite log size of each node.
        distance_attributes: Names of the user attributes crossed with the Tanner terms by the ``simple``
            specification, each a column of the user attribute schema.
    """

    specification: Literal["full", "simple"]
    distance_attributes: list[str]


@dataclass
class HomeZoneMFConfig(ModelConfig):
    """Config for the home-zone matrix factorisation (``HomeZoneMFBaseline``).

    Attributes:
        n_factors: Latent dimension of the home and node factors.
    """

    n_factors: int


@dataclass
class AnalysisConfig:
    """Result analysis configuration."""

    reference_model: str
    main_metric: str
    per_user_metric: str
    min_realised_size: int
    occupancy_thresholds: list[int]
    recall_curve_ks: list[int]
    run: str | None


@dataclass
class Config:
    """Top-level Hydra config: dataset config plus output paths."""

    data: DataConfig
    paths: OutputPaths
    trainer: TrainerConfig
    train: TrainConfig
    experiment: ExperimentConfig
    models: dict[str, ModelConfig]
    transfer: TransferConfig
    analysis: AnalysisConfig


VALID_CONFIGS = Literal["tpg", "thats", "cmap", "tts2016", "tts2022"]


def read_config(project_root: Path, verbose=True, data: VALID_CONFIGS = "tpg") -> Config:
    """Read the Hydra config for the given dataset.

    Args:
        project_root: Repo root; the config dir is resolved as ``project_root/activitygraphs/conf``.
        verbose: Print the resolved YAML to stdout.
        data: Dataset name, one of ``cmap``, ``thats``, ``tpg``, ``tts2016`` or ``tts2022``.

    Returns:
        Populated OmegaConf ``Config`` object.
    """
    _config_dir = str((project_root / "activitygraphs/conf").resolve())

    with initialize_config_dir(version_base=None, config_dir=_config_dir):
        cfg = compose(config_name="config", overrides=[f"data={data}"])

    if verbose:
        print(f"Loaded config file \n{OmegaConf.to_yaml(cfg)}")

    return cast(Config, cfg)

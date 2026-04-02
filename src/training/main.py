import logging

from src.common.config import get_settings
from src.common.errors import ServiceError
from src.common.logging import configure_logging
from src.training.service import run_training


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger(__name__)
    try:
        version = run_training(settings)
        if version is None:
            logger.info("Training completed without deploying a new model version.")
        else:
            logger.info("Training completed successfully with version '%s'.", version)
        return 0
    except ServiceError as exc:
        logger.exception("Training failed: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected training failure: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

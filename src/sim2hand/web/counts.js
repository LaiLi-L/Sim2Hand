// Translate the whole singular phrase so that the noun can appear anywhere.
const countLabel = (value, suffix) => value === 1 ? tr("1" + suffix) : value + tr(suffix);

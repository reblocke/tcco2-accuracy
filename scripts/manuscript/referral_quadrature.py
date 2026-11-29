"""Printed precision of absolute policy intervals at quadrature orders 32 and 64."""


def absolute_places(setting, policy, metric):
    # The two orders bracket the hundredths rounding boundary for the upper limit.
    return 1 if (setting, policy, metric) == ("pft", "fixed", "positive_wrong") else 2


def differences(setting, policy, coarse, fine):
    result = []
    for metric, interval in fine.items():
        places = absolute_places(setting, policy, metric)
        for bound, a, b in zip(
            ("lower", "median", "upper"),
            coarse[metric] if coarse[metric] is not None else (None,) * 3,
            interval if interval is not None else (None,) * 3,
            strict=True,
        ):
            if a is None or b is None:
                if a is b:
                    continue
                match = False
            else:
                match = f"{a:.{places}f}" == f"{b:.{places}f}"
                if match and f"{a:.2f}" == f"{b:.2f}":
                    continue
            result.append(
                dict(
                    policy=policy,
                    metric=metric,
                    bound=bound,
                    order_32=a,
                    order_64=b,
                    places=places,
                    printed_match=match,
                )
            )
    return result

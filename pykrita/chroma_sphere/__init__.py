from krita import DockWidgetFactory, DockWidgetFactoryBase, Krita

from .docker import ChromaSphereDocker

Krita.instance().addDockWidgetFactory(
    DockWidgetFactory(
        "chroma_sphere",
        getattr(DockWidgetFactoryBase, "DockRight", None)
        or DockWidgetFactoryBase.DockPosition.DockRight,
        ChromaSphereDocker,
    )
)

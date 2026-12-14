from krita import DockWidgetFactory, DockWidgetFactoryBase, Krita

from .docker import ZPickerDocker

Krita.instance().addDockWidgetFactory(
    DockWidgetFactory(
        "chroma_sphere",
        getattr(DockWidgetFactoryBase, "DockRight", None)
        or DockWidgetFactoryBase.DockPosition.DockRight,
        ZPickerDocker,
    )
)

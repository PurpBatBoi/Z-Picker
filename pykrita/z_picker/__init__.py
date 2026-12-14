from krita import DockWidgetFactory, DockWidgetFactoryBase, Krita

from .docker import ZPickerDocker

Krita.instance().addDockWidgetFactory(
    DockWidgetFactory(
        "z_picker",
        getattr(DockWidgetFactoryBase, "DockRight", None)
        or DockWidgetFactoryBase.DockPosition.DockRight,
        ZPickerDocker,
    )
)

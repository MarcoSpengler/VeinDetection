#include <pybind11/pybind11.h>
#include <pybind11/functional.h>
#include <pybind11/pytypes.h> 
#include <pybind11/numpy.h>       
#include <memory>
#include <iostream>
#include <cstdint>
#include "CamManager.h"

namespace py = pybind11;

PYBIND11_MODULE(mycam, m) {
    m.doc() = "Python-Bindings für CamManager";

    // freie Funktionen
    m.def("create_cam_manager", &dca::createCamManager, py::return_value_policy::reference);
    m.def("destroy_cam_manager", &dca::destroyCamManager);

    // CamManager
    py::class_<dca::CamManager>(m, "CamManager")
        .def("get_cam_count", &dca::CamManager::getCamCount)
        .def(
            "get_cam",
            &dca::CamManager::getCam,
            py::return_value_policy::reference,
            py::keep_alive<0, 1>()
        );

    // CamObject
    py::class_<dca::CamObject>(m, "CamObject")
        // Getter
        .def("get_width",          &dca::CamObject::getWidth)
        .def("get_height",         &dca::CamObject::getHeight)
        .def("get_channels",       &dca::CamObject::getChannels)
        .def("get_channel_depth",  &dca::CamObject::getChannel_depth)
        .def("get_exposure_time",  &dca::CamObject::getExposure_time)
        .def("get_fps",            &dca::CamObject::getFps)
        .def("get_flash",          &dca::CamObject::getFlash)
        .def("get_gain",           &dca::CamObject::getGain)

        // Setter
        .def("set_size",           &dca::CamObject::setSize)
        //.def("set_pixel_formats",  &dca::CamObject::setPixelFormat)
        .def("set_exposure_time",  &dca::CamObject::setExposure_time)
        .def("set_fps",            &dca::CamObject::setFps)
        .def("set_flash",          &dca::CamObject::setFlash)
        .def("set_gain",           &dca::CamObject::setGain)
        .def("set_auto_exposure",  &dca::CamObject::setAutoBrightness)

        // Aufnahme (GIL freigeben, falls intern blockiert)
        .def("start_capturing",    &dca::CamObject::startCapturing, py::call_guard<py::gil_scoped_release>())
        .def("stop_capturing",     &dca::CamObject::stopCapturing,  py::call_guard<py::gil_scoped_release>())
        .def("is_capturing",       &dca::CamObject::isCapturing)
        .def("start_recording",    &dca::CamObject::startRecording, py::call_guard<py::gil_scoped_release>())
        .def("stop_recording",     &dca::CamObject::stopRecording,  py::call_guard<py::gil_scoped_release>())
        .def("unbind_callback",   &dca::CamObject::unbindCallback)
        .def("set_file_path",      &dca::CamObject::setFilePath)

        .def("bind_callback", [](dca::CamObject& cam, py::function callback) {
            // Callback-Referenz dauerhaft halten
            auto cb_ref = std::make_shared<py::function>(std::move(callback));

            auto cb_wrapper = [cb_ref](const char* data, int size, uint64_t timestamp, uint32_t flags) {
                // Verhindert Aufrufe nach Python-Shutdown
                if (!Py_IsInitialized()) return;

                // GIL für Python-Arbeiten sichern
                py::gil_scoped_acquire gil;

                try {
                    // Zero-Copy NumPy-Array erstellen
                    py::array frame = py::array(py::buffer_info(
                        const_cast<char*>(data),             // Pointer zu den Daten
                        sizeof(uint8_t),                     // Elementgröße
                        py::format_descriptor<uint8_t>::format(),  // NumPy-Datentyp
                        1,                                   // 1D-Array (roher Buffer)
                        { size },                            // Shape = [size]
                        { sizeof(uint8_t) }                  // Strides
                    ));

                    // Callback aufrufen → Python bekommt NumPy direkt
                    (*cb_ref)(frame, size, timestamp, flags);

                } catch (const py::error_already_set& e) {
                    if (PyErr_ExceptionMatches(PyExc_SystemExit) || PyErr_ExceptionMatches(PyExc_KeyboardInterrupt)) {
                        throw;  // sauberes Beenden ermöglichen
                    }
                    py::print("[CPP CALLBACK ERROR]:", e.what());
                    PyErr_Clear();
                } catch (const std::exception& e) {
                    py::print("[CPP CALLBACK EXCEPTION]:", e.what());
                }
            };

            // SDK-Callback binden
            cam.bindCallback(cb_wrapper);
        })

        ;
}

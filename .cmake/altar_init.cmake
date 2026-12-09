# -*- cmake -*-
#
# michael a.g. aïvázis <michael.aivazis@para-sim.com>
#
# (c) 2013-present parasim inc
# (c) 2010-present california institute of technology
# all rights reserved
#

# setup cmake
function(altar_cmakeInit)
  # get the source directory
  get_filename_component(srcdir "${CMAKE_SOURCE_DIR}" REALPATH)
  # get the staging directory
  get_filename_component(stgdir "${CMAKE_BINARY_DIR}" REALPATH)
  # if we are building within the source directory
  if ("${srcdir}" STREQUAL "${stgdir}")
    # complain and bail
    message(FATAL_ERROR "in-source build detected; please run cmake in a build directory")
  endif()

  # host info
  # get
  string(TOLOWER ${CMAKE_HOST_SYSTEM_NAME} HOST_OS)
  string(TOLOWER ${CMAKE_HOST_SYSTEM_PROCESSOR} HOST_ARCH)
  # export
  set(HOST_OS ${HOST_OS} PARENT_SCOPE)
  set(HOST_ARCH ${HOST_ARCH} PARENT_SCOPE)
  set(HOST_PLATFORM ${HOST_OS}_${HOST_ARCH} PARENT_SCOPE)

  # quiet install
  set(CMAKE_INSTALL_MESSAGE LAZY PARENT_SCOPE)

  # all done
endfunction(altar_cmakeInit)


# setup the c++ compiler
function(altar_cxxInit)
  # pyre's own headers are c++23 now (e.g. {std::endian}, concepts like
  # {pyre::grid::concepts::PackingStrategy}); anything that includes them needs the same
  # standard, cuda extension modules included
  set(CMAKE_CXX_STANDARD 23 PARENT_SCOPE)
  set(CMAKE_CXX_STANDARD_REQUIRED ON PARENT_SCOPE)
  set(CMAKE_CXX_EXTENSIONS OFF PARENT_SCOPE)
  # all done
endfunction(altar_cxxInit)


# setup python
function(altar_pythonInit)
  # ask the executable for the module suffix
  execute_process(
    COMMAND ${Python_EXECUTABLE} -c
        "from sysconfig import get_config_var; print(get_config_var('EXT_SUFFIX'))"
    RESULT_VARIABLE PYTHON3_SUFFIX_STATUS
    OUTPUT_VARIABLE PYTHON3_SUFFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  # export
  set(PYTHON3_SUFFIX ${PYTHON3_SUFFIX} PARENT_SCOPE)
  # all done
endfunction(altar_pythonInit)


# describe the layout of the staging area
function(altar_stagingInit)
  # the layout
  set(ALTAR_STAGING_PACKAGES ${CMAKE_BINARY_DIR}/packages PARENT_SCOPE)
  # the headers the sources compile against: in the install prefix, where pyre's are too, or, for a
  # wheel, in the build, since the prefix is a new scratch directory each time, which would
  # rebuild everything
  if(SKBUILD)
    set(ALTAR_STAGING_INCLUDE ${CMAKE_BINARY_DIR}/include PARENT_SCOPE)
  else()
    set(ALTAR_STAGING_INCLUDE ${CMAKE_INSTALL_PREFIX}/include PARENT_SCOPE)
  endif()
  # all done
endfunction(altar_stagingInit)


# describe the installation layout
function(altar_destinationInit)
  # create variables to hold the roots in the install directory
  set(ALTAR_DEST_INCLUDE include PARENT_SCOPE)
  if(SKBUILD)
    # a wheel: the packages at its root, the shared libraries beside them, the scripts on the path
    set(ALTAR_DEST_PACKAGES . PARENT_SCOPE)
    set(ALTAR_DEST_LIB altar.libs PARENT_SCOPE)
    set(ALTAR_DEST_BIN ${SKBUILD_SCRIPTS_DIR} PARENT_SCOPE)
    # nothing to link from the install prefix, a scratch directory that won't exist at run time
    set(ALTAR_LINK_LIB "" PARENT_SCOPE)
  else()
    set(ALTAR_DEST_PACKAGES packages PARENT_SCOPE)
    set(ALTAR_DEST_LIB lib PARENT_SCOPE)
    set(ALTAR_DEST_BIN bin PARENT_SCOPE)
    set(ALTAR_LINK_LIB ${CMAKE_INSTALL_PREFIX}/lib ${PYRE_PREFIX_PATH}/lib PARENT_SCOPE)
  endif()
  # all done
endfunction(altar_destinationInit)


# stage the headers under {source} in {destination}, both relative to the include root of the
# install prefix; unlike file(COPY), configure_file reconfigures whenever one of them changes
function(altar_stageHeaders source destination)
  get_filename_component(source ${source} ABSOLUTE BASE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
  file(GLOB_RECURSE headers CONFIGURE_DEPENDS RELATIVE ${source} ${source}/*.h ${source}/*.icc)
  foreach(header ${headers})
    configure_file(${source}/${header}
      ${ALTAR_STAGING_INCLUDE}/${destination}/${header} COPYONLY)
  endforeach()
  # all done
endfunction(altar_stageHeaders)


# ask git for the most recent tag and use it to build the version
function(altar_getVersion)
  # git
  find_package(Git REQUIRED)
  # get tag info
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --tags --long --always --match "v[0-9]*"
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    RESULT_VARIABLE GIT_DESCRIBE_STATUS
    OUTPUT_VARIABLE GIT_DESCRIBE_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )

  # the parser of the "git describe" result
  set(GIT_DESCRIBE "v([0-9]+)\\.([0-9]+)\\.([0-9]+)-([0-9]+)-g(.+)" )

  if(GIT_DESCRIBE_VERSION MATCHES ${GIT_DESCRIBE})
      # parse the bits
      string(REGEX REPLACE ${GIT_DESCRIBE} "\\1" REPO_MAJOR ${GIT_DESCRIBE_VERSION} )
      string(REGEX REPLACE ${GIT_DESCRIBE} "\\2" REPO_MINOR ${GIT_DESCRIBE_VERSION})
      string(REGEX REPLACE ${GIT_DESCRIBE} "\\3" REPO_MICRO ${GIT_DESCRIBE_VERSION})
      string(REGEX REPLACE ${GIT_DESCRIBE} "\\5" REPO_COMMIT ${GIT_DESCRIBE_VERSION})
  else()
      set(REPO_MAJOR 1)
      set(REPO_MINOR 0)
      set(REPO_MICRO 0)
      set(REPO_COMMIT ${GIT_DESCRIBE_VERSION})
  endif()

  # export our local variables
  set(REPO_MAJOR ${REPO_MAJOR} PARENT_SCOPE)
  set(REPO_MINOR ${REPO_MINOR} PARENT_SCOPE)
  set(REPO_MICRO ${REPO_MICRO} PARENT_SCOPE)
  set(REPO_COMMIT ${REPO_COMMIT} PARENT_SCOPE)

  # get a timestamp
  string(TIMESTAMP TODAY UTC)

  # set the variables used in the package meta-data files
  set(MAJOR ${REPO_MAJOR} PARENT_SCOPE)
  set(MINOR ${REPO_MINOR} PARENT_SCOPE)
  set(MICRO ${REPO_MICRO} PARENT_SCOPE)
  set(REVISION ${REPO_COMMIT} PARENT_SCOPE)
  set(TODAY ${TODAY} PARENT_SCOPE)

  # all done
endfunction(altar_getVersion)


# end of file
